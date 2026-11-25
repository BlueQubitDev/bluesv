"""bluesv GPU implementation of the cuStateVec M1 + M2 API surface.

Function names, argument order and semantics mirror ``cuquantum.custatevec``
as exercised by ``src/bluesv/tests/realsv.py``: state vectors arrive as raw device
pointers (or CuPy arrays), matrices and outputs as raw host pointers (or NumPy
arrays), and everything is deterministic given caller-supplied ``randnum``s.

All conventions come from :mod:`bluesv.ref`, which is itself differentially
validated against the real library -- validation helpers (``check_bits``,
``check_compute_type``, ...) are imported from there rather than duplicated.
"""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np

import cupy as cp

from bluesv.ref.apply import check_compute_type, matrix_from_buffer
from bluesv.ref.enums import (
    CollapseOp,
    MatrixLayout,
    Pauli,
    SamplerOutput,
    StateVectorType,
)
from bluesv.ref.indexing import check_bits, deposit_bits
from bluesv.ref.permute import check_swapped_bits, swap_mask_and_value

from ._helpers import (
    IndexPlan,
    device_sv,
    grid_1d,
    host_array,
    host_matrix,
    ints_struct,
    offs_struct,
    plan_groups,
    target_offsets,
)
from ._module import (
    MAX_REGISTER_TARGETS,
    MAX_TARGETS,
    MAX_TEMPLATED_TARGETS,
    elem_type,
    kernel,
)
from .handle import (  # noqa: F401  (re-exported as part of the API surface)
    DEFAULT_WORKSPACE_SIZE,
    MATRIX_CACHE_MAX_BYTES,
    VERSION,
    create,
    destroy,
    get_default_workspace_size,
    get_handle,
    get_version,
    set_stream,
    set_workspace,
)

__all__ = [
    "create", "destroy", "get_version", "get_default_workspace_size",
    "set_workspace", "set_stream",
    "initialize_state_vector",
    "apply_matrix", "apply_matrix_get_workspace_size",
    "apply_generalized_permutation_matrix",
    "apply_generalized_permutation_matrix_get_workspace_size",
    "apply_pauli_rotation",
    "abs2sum_on_z_basis", "abs2sum_array",
    "collapse_on_z_basis", "collapse_by_bit_string",
    "measure_on_z_basis", "batch_measure",
    "swap_index_bits",
    "compute_expectation", "compute_expectation_get_workspace_size",
    "compute_expectations_on_pauli_basis",
    "sampler_create", "sampler_preprocess", "sampler_get_squared_norm",
    "sampler_sample", "sampler_destroy",
]

_CUDA_DTYPE = {0: np.float32, 1: np.float64, 4: np.complex64, 5: np.complex128}

#: threads per block for the elementwise / reduction kernels
_TPB = 256
#: groups per block in ``apply_matrix_multi`` -- must equal the kernel's
#: ``APPLY_GROUPS_PER_BLOCK`` (a full warp of consecutive groups)
_APPLY_GPB = 32
#: shared-memory budget below which the gate matrix is staged in shared memory
_MAX_SHARED = 40 * 1024
#: reduction partial-sum block cap (keeps the host-side final sum tiny)
_MAX_RED_BLOCKS = 1024
#: sampler switch-over point recorded from the real library (README, M1 notes)
_SAMPLER_FULL_MAX_BITS = 18


def _dtype(x):
    """Accept a NumPy dtype, a Python type, or a ``cudaDataType`` enum value."""
    if isinstance(x, (int, np.integer)) and not isinstance(x, bool):
        try:
            return np.dtype(_CUDA_DTYPE[int(x)])
        except KeyError:
            raise TypeError(f"unsupported cudaDataType {int(x)}") from None
    return np.dtype(x)


def _is_null(x):
    """True for a C-style null argument (``None`` or a zero pointer)."""
    return x is None or (isinstance(x, (int, np.integer)) and int(x) == 0)


def _shared_scratch():
    """Dynamic shared memory for :func:`block_reduce_sum` (32 doubles)."""
    return 32 * 8


# =====================================================================
# initialize
# =====================================================================

def initialize_state_vector(handle, sv, sv_data_type, n_index_bits, sv_type):
    """``custatevecInitializeStateVector``: ZERO / UNIFORM / GHZ / W."""
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        dim = 1 << int(n_index_bits)
        t = StateVectorType(sv_type)
        if t == StateVectorType.UNIFORM:
            d.fill(1.0 / np.sqrt(dim))
        else:
            d.fill(0)
            if t == StateVectorType.ZERO:
                d[0] = 1
            elif t == StateVectorType.GHZ:
                amp = 1.0 / np.sqrt(2.0)
                d[0] = amp
                d[dim - 1] = amp
            elif t == StateVectorType.W:
                amp = 1.0 / np.sqrt(int(n_index_bits))
                idx = cp.asarray([1 << q for q in range(int(n_index_bits))],
                                 dtype=cp.int64)
                d[idx] = amp
            else:
                raise ValueError(f"unknown state vector type {sv_type}")
    return sv


# =====================================================================
# apply_matrix
# =====================================================================

def apply_matrix_get_workspace_size(
    handle, sv_data_type, n_index_bits, matrix, matrix_data_type, layout,
    adjoint, n_targets, n_controls, compute_type,
):
    """``custatevecApplyMatrixGetWorkspaceSize``.

    Our kernels keep the gate matrix in handle-owned memory (the workspace's
    bump allocator, or the handle's matrix cache), so no caller-supplied extra
    workspace is ever required.  This matches the real
    library exactly for <= 5 targets (0 bytes, see
    ``fixtures/real_workspace_sizes.json``) and is strictly more permissive
    above that -- callers that honour the returned size still work.
    """
    if int(n_targets) > MAX_TARGETS:
        raise ValueError(
            f"bluesv supports at most {MAX_TARGETS} targets, got {n_targets}")
    return 0


def _prepare_matrix(h, matrix, dim, layout, adjoint, sv_dtype, matrix_data_type,
                    compute_type):
    """Normalize the caller's matrix into a row-major device array.

    Layout, adjoint and (possible) higher matrix precision are all resolved
    host-side, exactly as plan section 4 prescribes, so the kernels only ever
    see a contiguous row-major matrix in the state-vector precision.

    Two shortcuts, both invisible to the caller:

    * a **device-resident** matrix that is already row-major in the state
      vector's precision (the ``--location device`` benchmark config) is used
      in place, with no round trip through host memory at all;
    * otherwise the normalized copy is cached on the handle **by content**, so
      replaying a circuit re-uploads nothing.  The key carries every argument
      the normalization and the validation depend on, so a cache hit is the
      same matrix that a miss would have produced.
    """
    if (isinstance(matrix, cp.ndarray) and not adjoint
            and MatrixLayout(layout) == MatrixLayout.ROW
            and matrix.dtype == sv_dtype and matrix.size == dim * dim
            and matrix.flags.c_contiguous):
        check_compute_type(sv_dtype, sv_dtype, compute_type)
        return matrix.reshape(-1)

    buf = host_matrix(matrix, dim * dim, _dtype(matrix_data_type))
    key = None
    if buf.nbytes <= MATRIX_CACHE_MAX_BYTES:
        key = (buf.tobytes(), buf.dtype.str, dim, int(layout), bool(adjoint),
               sv_dtype.str, int(compute_type))
        dev = h._matrices.get(key)
        if dev is not None:
            return dev
    m = matrix_from_buffer(buf, dim, layout)
    check_compute_type(sv_dtype, np.dtype(m.dtype), compute_type)
    if adjoint:
        m = m.conj().T
    m = np.ascontiguousarray(m, dtype=sv_dtype)
    if key is None:
        return h.upload(m)
    return h.cached_upload(key, m)


#: amplitudes staged per block by ``apply_matrix_stage`` (16 KiB at C64).
#: Tuned on an A100: smaller starves the memory pipeline, larger costs
#: occupancy.  Overridable for tuning experiments.
_STAGE_ELEMS = int(os.environ.get("BLUESV_STAGE_ELEMS", 2048))


def _stage_plan(targets, controls, n_index_bits, n_fixed, k, esize):
    """Launch geometry for the low-target-bit staging kernel, or ``None``.

    Returns ``(lognb, spos, srank, shared_bytes)``.  The kernel needs the whole
    block's footprint to be one contiguous run of ``2^(k + lognb)``
    amplitudes, which holds iff every target bit is inside that window and no
    control bit is (a control below the window would punch holes in it).

    ``None`` means "use ``apply_matrix_small``", which is the right answer
    whenever its own loads are already near-contiguous: consecutive group ids
    differ by ``2^p0`` amplitudes, ``p0`` being the lowest *free* index bit, so
    at ``2^p0 * itemsize <= 32`` (one sector) each warp load is already a
    single well-formed request and the staging round trip is pure overhead.
    """
    n = int(n_index_bits)
    dim = 1 << k
    fixed = set(targets) | set(controls)
    free = [b for b in range(n) if b not in fixed]
    if not free:
        return None
    if (1 << free[0]) * esize <= 32:
        return None
    # free bits below the top target: the window has to reach past every target
    need = sum(1 for b in free if b < max(targets))
    hi = min(len(free), 10)                      # 1024 threads per block
    while hi >= need and (dim * ((1 << hi) + 1) + dim * dim) * esize > _MAX_SHARED:
        hi -= 1
    need = max(need, 5)                          # at least a warp per block
    if hi < need:
        return None
    want = max(0, (max(_STAGE_ELEMS // dim, 1)).bit_length() - 1)
    lognb = min(hi, max(need, want))
    # the window is the low ``w`` index bits: k targets, the controls below
    # them, and exactly ``lognb`` free bits
    w = free[lognb] if lognb < len(free) else n
    cpos = sorted(c for c in controls if c < w)
    # Staging only pays for itself with a wide enough block, and the shared
    # budget above caps the block at 2^lognb threads.  At k=5 that cap is 64
    # (C64) / 32 (C128) and the one-thread-per-group register kernel wins --
    # measured on an A100, low targets, GB/s staged vs register:
    #
    #   n=28 C64  k=5, 1 control : 505 vs 566     n=27 C128 k=5, no control :
    #   n=28 C64  k=5, 2 controls: 481 vs 562       607 vs 848
    #
    # while uncontrolled k=5 at C64 (a 64-thread block) still wants staging,
    # 806 vs 508.  Hence: 64 threads minimum, 128 when the window has to carry
    # control bits as well.
    if lognb < (7 if cpos else 6):
        return None
    # target positions with the in-window control bits squeezed out
    tfree = [t - sum(1 for c in cpos if c < t) for t in targets]
    order = sorted(range(k), key=lambda j: tfree[j])
    spos = [tfree[j] for j in order]
    shared = (dim * ((1 << lognb) + 1) + dim * dim) * esize
    contig = tfree == list(range(k))
    clomask = [(1 << c) - 1 for c in cpos]
    return lognb, spos, order, shared, contig, clomask


class _ApplyLaunch:
    """Everything about an ``apply_matrix`` launch except the two pointers.

    Grid, block, dynamic shared memory, the kernel object and the whole
    by-value argument tail depend only on the *index geometry* of the call
    (index bits, targets, controls, control values, precision) -- never on the
    state vector or the gate matrix.  Callers that drive us in a loop replay
    the same handful of geometries, so this is memoized (:func:`_apply_plan`)
    and the per-call host work collapses to two pointer lookups and the launch
    itself.
    """

    __slots__ = ("n_groups", "grid", "block", "shared", "tail", "fn", "off")

    def __init__(self, n_groups, grid, block, shared, tail, fn, off=None):
        self.n_groups = n_groups
        self.grid = grid
        self.block = block
        self.shared = shared
        self.tail = tail
        self.fn = fn
        self.off = off

    def launch(self, d, mat):
        self.fn(self.grid, self.block, (d, mat) + self.tail,
                shared_mem=self.shared)


@lru_cache(maxsize=4096)
def _apply_plan(n_index_bits, targets, controls, cbv, dtype_char):
    """Memoized :class:`_ApplyLaunch` for one ``apply_matrix`` geometry.

    Validation lives here too (``plan_groups`` -> ``check_bits``): its outcome
    is a pure function of the cache key, so a hit is exactly as safe as a miss.
    """
    dtype = np.dtype(dtype_char)
    k = len(targets)
    dim = 1 << k
    targets, controls, plan = plan_groups(
        n_index_bits, list(targets), list(controls), list(cbv))
    t = elem_type(dtype)
    esize = dtype.itemsize
    off = target_offsets(targets)
    pa = plan.args()

    if k <= MAX_REGISTER_TARGETS:
        stage = _stage_plan(targets, controls, n_index_bits, plan.n_fixed,
                            k, esize)
        if stage is not None:
            lognb, spos, srank, shared, contig, clomask = stage
            fn = kernel(f"apply_matrix_stage<{t}, {k}, "
                        f"{'true' if contig else 'false'}, "
                        f"{'true' if clomask else 'false'}>")
            tail = (*pa, ints_struct(spos), ints_struct(srank),
                    ints_struct(clomask), np.int32(len(clomask)),
                    np.int32(lognb), np.int64(plan.n_groups))
            return _ApplyLaunch(plan.n_groups,
                                (int(plan.n_groups >> lognb),), (1 << lognb,),
                                shared, tail, fn)
        fn = kernel(f"apply_matrix_small<{t}, {k}>")
        blocks = (plan.n_groups + _TPB - 1) // _TPB
        tail = (*pa, offs_struct(off), np.int64(plan.n_groups))
        return _ApplyLaunch(plan.n_groups, (max(1, blocks),), (_TPB,), 0,
                            tail, fn)

    if k <= MAX_TEMPLATED_TARGETS:
        ty = min(dim, _TPB // _APPLY_GPB)
        amp_bytes = _APPLY_GPB * dim * esize
        mat_bytes = dim * dim * esize
        mat_shared = (amp_bytes + mat_bytes) <= _MAX_SHARED
        shared = amp_bytes + (mat_bytes if mat_shared else 0)
        fn = kernel(f"apply_matrix_multi<{t}, {k}, "
                    f"{'true' if mat_shared else 'false'}>")
        blocks = (plan.n_groups + _APPLY_GPB - 1) // _APPLY_GPB
        tail = (*pa, offs_struct(off), np.int64(plan.n_groups))
        return _ApplyLaunch(plan.n_groups, (int(blocks),),
                            (_APPLY_GPB, ty), shared, tail, fn)

    # k >= 7: the offset table is too big for a by-value struct, so it is
    # uploaded per call and spliced into the tail by the caller.
    fn = kernel(f"apply_matrix_generic<{t}>")
    tail = (*pa, np.int32(dim), np.int64(plan.n_groups))
    return _ApplyLaunch(plan.n_groups, (int(plan.n_groups),),
                        (min(dim, 256),), dim * esize, tail, fn, off)


def apply_matrix(
    handle, sv, sv_data_type, n_index_bits, matrix, matrix_data_type, layout,
    adjoint, targets, n_targets, controls, control_bit_values, n_controls,
    compute_type, extra_workspace=0, extra_workspace_size_in_bytes=0,
):
    """``custatevecApplyMatrix``: apply a 2^k x 2^k gate in place.

    Kernel dispatch (plan section 4), thresholds chosen from measured A100
    bandwidth (``python -m bluesv.tools.perf_smoke``):

    * ``k <= 5``  -> ``apply_matrix_small``: one thread owns one 2^k group,
      amplitudes in registers, matrix in static shared memory.  Fastest all
      the way to k=5; k=6 cannot use it because a C128 64x64 matrix needs
      64 KiB of static shared memory.
    * ``k = 6``   -> ``apply_matrix_multi``: a warp of 32 consecutive groups
      per block with the lanes on ``threadIdx.y``, amplitudes staged lane-major
      in shared memory, matrix in shared memory when it fits.
    * ``k >= 7``  -> ``apply_matrix_generic``: one block per group, runtime
      dim, matrix in global memory (rare -- only from fused gates).

    Controls are folded into the group enumeration, so a control halves the
    touched volume rather than being tested per amplitude.
    """
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    k = int(n_targets)
    if k == 0:
        raise ValueError("at least one target is required")
    if k > MAX_TARGETS:
        raise ValueError(
            f"bluesv supports at most {MAX_TARGETS} targets, got {k}")
    dim = 1 << k
    lp = _apply_plan(int(n_index_bits), tuple(targets)[:k],
                     tuple(controls or ())[: int(n_controls)],
                     tuple(control_bit_values or ())[: int(n_controls)],
                     dtype.char)

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        mat = _prepare_matrix(h, matrix, dim, layout, adjoint, dtype,
                              matrix_data_type, compute_type)
        if lp.n_groups == 0:
            return sv
        if lp.off is None:
            lp.launch(d, mat)
        else:
            # k >= 7: the offset table lives in the workspace, not in a struct
            toff = h.upload(lp.off)
            lp.fn(lp.grid, lp.block, (d, mat, toff) + lp.tail,
                  shared_mem=lp.shared)
    return sv


# =====================================================================
# apply_generalized_permutation_matrix
# =====================================================================

def apply_generalized_permutation_matrix_get_workspace_size(
    handle, sv_data_type, n_index_bits, permutation, diagonals,
    diagonals_data_type, targets, n_targets, n_controls,
):
    """``custatevecApplyGeneralizedPermutationMatrixGetWorkspaceSize`` -> 0.

    The real library reports 0 across the whole probed grid; so do we.
    """
    return 0


def _perm_and_diag(permutation, diagonals, dim, adjoint, sv_dtype,
                   diagonals_data_type):
    """Resolve ``A = D P`` (and its adjoint) into a (perm, diag) pair.

    ``A[i, permutation[i]] = diagonals[i]``.  For the adjoint,
    ``A^dagger[i, perm^-1[i]] = conj(d[perm^-1[i]])`` -- still a generalized
    permutation, so the adjoint never needs a dense fallback.
    """
    permutation = None if _is_null(permutation) else permutation
    diagonals = None if _is_null(diagonals) else diagonals
    if permutation is None and diagonals is None:
        raise ValueError("at least one of permutation / diagonals must be given")

    if permutation is None:
        perm = None
    else:
        # host pointer / NumPy / CuPy, exactly like ``diagonals`` below --
        # ``np.asarray`` alone would reject a device-resident permutation table.
        perm = host_matrix(permutation, dim, np.int64).reshape(-1)
        perm = perm.astype(np.int64, copy=False)
        if perm.size != dim:
            raise ValueError(f"permutation must have {dim} entries")
        if np.sort(perm).tolist() != list(range(dim)):
            raise ValueError("permutation must be a permutation of range(2**n_targets)")

    if diagonals is None:
        diag = None
    else:
        ddt = _dtype(diagonals_data_type)
        diag = host_matrix(diagonals, dim, ddt).reshape(-1)
        if diag.dtype != ddt:
            diag = diag.astype(ddt, copy=False)
        if diag.size != dim:
            raise ValueError(f"diagonals must have {dim} entries")
        diag = diag.astype(sv_dtype, copy=False)

    if adjoint:
        if perm is None:
            diag = None if diag is None else np.conj(diag)
        else:
            inv = np.argsort(perm).astype(np.int64)
            diag = None if diag is None else np.conj(diag[inv])
            perm = inv
    return perm, diag


def apply_generalized_permutation_matrix(
    handle, sv, sv_data_type, n_index_bits, permutation, diagonals,
    diagonals_data_type, adjoint, targets, n_targets, controls,
    control_bit_values, n_controls, extra_workspace=0,
    extra_workspace_size_in_bytes=0,
):
    """``custatevecApplyGeneralizedPermutationMatrix``: apply ``A = D P``.

    Pure-diagonal (``permutation is None``) takes the elementwise fast path --
    one coalesced thread per touched amplitude, matrix index recovered by a
    ``pext`` of the target bits.  With a permutation, a block-cooperative
    gather stages the 2^k group in shared memory first.
    """
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    k = int(n_targets)
    if k == 0:
        raise ValueError("at least one target is required")
    if k > MAX_TARGETS:
        raise ValueError(
            f"bluesv supports at most {MAX_TARGETS} targets, got {k}")
    dim = 1 << k
    targets = list(targets)[:k]
    controls = list(controls or ())[: int(n_controls)]
    cbv = list(control_bit_values or ())[: int(n_controls)]

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        targets, controls, plan = plan_groups(
            n_index_bits, targets, controls, cbv)
        perm, diag = _perm_and_diag(permutation, diagonals, dim, adjoint,
                                    dtype, diagonals_data_type)
        if plan.n_groups == 0:
            return sv
        t = elem_type(dtype)
        esize = dtype.itemsize

        if perm is None:
            # ---- diagonal-only fast path: elementwise multiply
            if diag is None:
                return sv
            ctrl_plan = IndexPlan(n_index_bits, controls, plan.base_value)
            dev_diag = h.upload(diag)
            blocks, threads = grid_1d(ctrl_plan.n_groups, _TPB)
            kernel(f"apply_diagonal<{t}>")(
                (blocks,), (threads,),
                (d, dev_diag, *ctrl_plan.args(), ints_struct(targets),
                 np.int32(k), np.int64(ctrl_plan.n_groups)))
        else:
            dev_perm = h.upload(perm)
            has_diag = diag is not None
            dev_diag = h.upload(diag if has_diag
                                else np.zeros(1, dtype=dtype))
            toff = h.upload(target_offsets(targets))
            tpg = min(dim, 64)
            gpb = max(1, 256 // tpg)
            blocks = (plan.n_groups + gpb - 1) // gpb
            kernel(f"apply_genperm<{t}>")(
                (int(blocks),), (tpg, gpb),
                (d, dev_diag, dev_perm, toff, *plan.args(), np.int32(dim),
                 np.int64(plan.n_groups), np.int32(1 if has_diag else 0)),
                shared_mem=gpb * dim * esize)
    return sv


# =====================================================================
# apply_pauli_rotation
# =====================================================================

def _pauli_masks(paulis, targets):
    """(xor mask, Y mask, Z mask, #Y) for a Pauli string on ``targets``."""
    xmask = ymask = zmask = 0
    ny = 0
    for p, t in zip(paulis, targets):
        p = Pauli(p)
        if p == Pauli.X:
            xmask |= 1 << t
        elif p == Pauli.Y:
            xmask |= 1 << t
            ymask |= 1 << t
            ny += 1
        elif p == Pauli.Z:
            zmask |= 1 << t
    return xmask, ymask, zmask, ny


def apply_pauli_rotation(
    handle, sv, sv_data_type, n_index_bits, theta, paulis, targets, n_targets,
    controls, control_bit_values, n_controls,
):
    """``custatevecApplyPauliRotation``: ``exp(+i theta P)`` in one fused kernel.

    ``exp(i theta P) = cos(theta) I + i sin(theta) P`` -- no workspace, no
    matrix.  ``P`` pairs index ``i`` with ``i ^ xor_mask``; the pair is owned by
    a single thread (enumerated with the lowest flipped bit pinned to 0), so
    the update is in place and race-free.  A pure I/Z string degenerates to a
    diagonal kernel.
    """
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    k = int(n_targets)
    targets = list(targets)[:k]
    paulis = [Pauli(p) for p in list(paulis)[:k]]
    if len(paulis) != len(targets):
        raise ValueError("paulis and targets must have the same length")
    controls = list(controls or ())[: int(n_controls)]
    cbv = list(control_bit_values or ())[: int(n_controls)]

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        targets, controls, plan = plan_groups(
            n_index_bits, targets, controls, cbv)
        xmask, ymask, zmask, ny = _pauli_masks(paulis, targets)
        ctrl_plan = IndexPlan(n_index_bits, controls, plan.base_value)
        cth, sth = float(np.cos(theta)), float(np.sin(theta))
        t = elem_type(dtype)

        if xmask == 0:
            blocks, threads = grid_1d(ctrl_plan.n_groups, _TPB)
            kernel(f"pauli_diag<{t}>")(
                (blocks,), (threads,),
                (d, np.float64(cth), np.float64(sth), np.int64(zmask),
                 *ctrl_plan.args(), np.int64(ctrl_plan.n_groups)))
        else:
            b0 = (xmask & -xmask).bit_length() - 1
            pair_plan = IndexPlan(n_index_bits, controls + [b0],
                                  ctrl_plan.base_value)
            blocks, threads = grid_1d(pair_plan.n_groups, _TPB)
            kernel(f"pauli_pair<{t}>")(
                (blocks,), (threads,),
                (d, np.float64(cth), np.float64(sth), np.int64(xmask),
                 np.int64(ymask), np.int64(zmask), np.int32(ny),
                 *pair_plan.args(), np.int64(pair_plan.n_groups)))
    return sv


# =====================================================================
# abs2sum
# =====================================================================

def _abs2sum_z_device(h, d, n_index_bits, basis_bits, dtype):
    n = 1 << int(n_index_bits)
    mask = 0
    for b in basis_bits:
        mask |= 1 << b
    blocks = max(1, min((n + _TPB - 1) // _TPB, _MAX_RED_BLOCKS))
    partials = h.scratch(2 * blocks, np.float64)
    kernel(f"abs2sum_z<{elem_type(dtype)}>")(
        (blocks,), (_TPB,), (d, np.int64(n), np.int64(mask), partials),
        shared_mem=_shared_scratch())
    # TODO(M3): the final CuPy .sum() is a second kernel launch; fold it into
    # a single-block finalizer once launch overhead is being profiled.
    return partials.reshape(blocks, 2).sum(axis=0)


def abs2sum_on_z_basis(handle, sv, sv_data_type, n_index_bits, get_parity0,
                       get_parity1, basis_bits, n_basis_bits):
    """``custatevecAbs2SumOnZBasis`` -> ``(abs2sum0, abs2sum1)``."""
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    basis_bits = check_bits(list(basis_bits)[: int(n_basis_bits)],
                            n_index_bits, "basis_bits")
    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        tot = cp.asnumpy(_abs2sum_z_device(h, d, n_index_bits, basis_bits, dtype))
    s0 = float(tot[0]) if get_parity0 else None
    s1 = float(tot[1]) if get_parity1 else None
    return s0, s1


def _abs2sum_bins_device(h, d, n_index_bits, bit_ordering, mask_bit_string,
                         mask_ordering, dtype):
    """Masked marginal bins as a device fp64 array of length ``2**len``."""
    bit_ordering = check_bits(bit_ordering, n_index_bits, "bit_ordering")
    mask_ordering = check_bits(mask_ordering, n_index_bits, "mask_ordering")
    mask_bit_string = [int(b) for b in (mask_bit_string or ())]
    if len(mask_bit_string) != len(mask_ordering):
        raise ValueError("mask_bit_string and mask_ordering must have equal length")
    if set(bit_ordering) & set(mask_ordering):
        raise ValueError("bit_ordering and mask_ordering must be disjoint")

    mask_value = int(deposit_bits(
        np.int64(sum(v << j for j, v in enumerate(mask_bit_string))),
        mask_ordering))
    plan = IndexPlan(n_index_bits, list(bit_ordering) + list(mask_ordering))
    n_bins = 1 << len(bit_ordering)
    n_chunks = max(1, min(64, (plan.n_groups + _TPB - 1) // _TPB))
    partials = h.scratch(n_bins * n_chunks, np.float64)
    kernel(f"abs2sum_bins<{elem_type(dtype)}>")(
        (n_bins, n_chunks), (_TPB,),
        (d, partials, *plan.args()[:2], ints_struct(bit_ordering),
         np.int32(len(bit_ordering)), np.int64(mask_value),
         np.int64(plan.n_groups), np.int32(n_chunks)),
        shared_mem=_shared_scratch())
    return partials.reshape(n_bins, n_chunks).sum(axis=1)


def abs2sum_array(handle, sv, sv_data_type, n_index_bits, abs2sum,
                  bit_ordering, bit_ordering_len, mask_bit_string,
                  mask_ordering, mask_len):
    """``custatevecAbs2SumArray``: masked marginal over ``bit_ordering``."""
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    bit_ordering = list(bit_ordering)[: int(bit_ordering_len)]
    mask_ordering = list(mask_ordering or ())[: int(mask_len)]
    mask_bit_string = list(mask_bit_string or ())[: int(mask_len)]
    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        out = _abs2sum_bins_device(h, d, n_index_bits, bit_ordering,
                                   mask_bit_string, mask_ordering, dtype)
        host = cp.asnumpy(out)
    host_array(abs2sum, host.size, np.float64)[:] = host
    return host


# =====================================================================
# collapse / measure
# =====================================================================

def collapse_on_z_basis(handle, sv, sv_data_type, n_index_bits, parity,
                        basis_bits, n_basis_bits, norm):
    """``custatevecCollapseOnZBasis``: zero the other parity, scale by 1/sqrt(norm).

    ``norm`` is used verbatim -- the library never recomputes it.
    """
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    basis_bits = check_bits(list(basis_bits)[: int(n_basis_bits)],
                            n_index_bits, "basis_bits")
    if int(parity) not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    mask = 0
    for b in basis_bits:
        mask |= 1 << b
    n = 1 << int(n_index_bits)
    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        blocks, threads = grid_1d(n, _TPB)
        kernel(f"collapse_z<{elem_type(dtype)}>")(
            (blocks,), (threads,),
            (d, np.int64(n), np.int64(mask), np.int32(int(parity)),
             np.float64(1.0 / np.sqrt(float(norm)))))
    return sv


def _bit_string_mask(n_index_bits, bit_string, bit_ordering):
    bit_ordering = check_bits(bit_ordering, n_index_bits, "bit_ordering")
    bit_string = [int(b) for b in bit_string]
    if len(bit_string) != len(bit_ordering):
        raise ValueError("bit_string and bit_ordering must have equal length")
    if any(b not in (0, 1) for b in bit_string):
        raise ValueError("bit_string entries must be 0 or 1")
    mask = value = 0
    for b, pos in zip(bit_string, bit_ordering):
        mask |= 1 << pos
        value |= b << pos
    return mask, value


def collapse_by_bit_string(handle, sv, sv_data_type, n_index_bits, bit_string,
                           bit_ordering, bit_string_len, norm):
    """``custatevecCollapseByBitString``: project, then scale by 1/sqrt(norm)."""
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    bit_string = list(bit_string)[: int(bit_string_len)]
    bit_ordering = list(bit_ordering)[: int(bit_string_len)]
    mask, value = _bit_string_mask(n_index_bits, bit_string, bit_ordering)
    n = 1 << int(n_index_bits)
    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        blocks, threads = grid_1d(n, _TPB)
        kernel(f"collapse_bs<{elem_type(dtype)}>")(
            (blocks,), (threads,),
            (d, np.int64(n), np.int64(mask), np.int64(value),
             np.float64(1.0 / np.sqrt(float(norm)))))
    return sv


def measure_on_z_basis(handle, sv, sv_data_type, n_index_bits, basis_bits,
                       n_basis_bits, randnum, collapse):
    """``custatevecMeasureOnZBasis`` -> parity, optionally collapsing in place."""
    if not 0.0 <= float(randnum) < 1.0:
        raise ValueError("randnum must be in [0, 1)")
    s0, s1 = abs2sum_on_z_basis(handle, sv, sv_data_type, n_index_bits, True,
                                True, basis_bits, n_basis_bits)
    parity = 0 if float(randnum) < s0 / (s0 + s1) else 1
    if CollapseOp(collapse) == CollapseOp.NORMALIZE_AND_ZERO:
        collapse_on_z_basis(handle, sv, sv_data_type, n_index_bits, parity,
                            basis_bits, n_basis_bits, s0 if parity == 0 else s1)
    return parity


def batch_measure(handle, sv, sv_data_type, n_index_bits, bit_string,
                  bit_ordering, bit_string_len, randnum, collapse):
    """``custatevecBatchMeasure``.

    The cumulative marginal is enumerated over the measured bits in *ascending
    state-vector bit position* order (README convention #2); ``bit_ordering``
    only decides which output slot each measured bit lands in.
    """
    if not 0.0 <= float(randnum) < 1.0:
        raise ValueError("randnum must be in [0, 1)")
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    bit_ordering = check_bits(list(bit_ordering)[: int(bit_string_len)],
                              n_index_bits, "bit_ordering")
    sorted_bits = sorted(bit_ordering)

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        marginal = cp.asnumpy(
            _abs2sum_bins_device(h, d, n_index_bits, sorted_bits, (), (), dtype))
    total = float(marginal.sum())
    cumulative = np.cumsum(marginal) / total
    k = int(np.searchsorted(cumulative, float(randnum), side="right"))
    k = min(k, marginal.size - 1)

    value = {b: (k >> j) & 1 for j, b in enumerate(sorted_bits)}
    bits = [value[b] for b in bit_ordering]

    if CollapseOp(collapse) == CollapseOp.NORMALIZE_AND_ZERO:
        collapse_by_bit_string(handle, sv, sv_data_type, n_index_bits, bits,
                               bit_ordering, len(bits), float(marginal[k]))
    if bit_string is not None and not isinstance(bit_string, (list, tuple)) \
            and not (isinstance(bit_string, int) and bit_string == 0):
        host_array(bit_string, len(bits), np.int32)[:] = np.asarray(
            bits, dtype=np.int32)
    return bits


# =====================================================================
# swap_index_bits
# =====================================================================

def swap_index_bits(handle, sv, sv_data_type, n_index_bits, swapped_bits,
                    n_swapped_bits, mask_bit_string, mask_ordering, mask_len):
    """``custatevecSwapIndexBits``: ``new[i] = old[sigma(i)]`` in place.

    ``sigma`` is the simultaneous product of the given (disjoint) bit
    transpositions; the mask constrains the **source** index, so element
    ``i`` is rewritten iff ``sigma(i)`` matches ``mask_bit_string`` /
    ``mask_ordering`` and the masked case is a copy, not a permutation.
    In place, zero workspace -- the real
    library has no workspace-size query for this entry point.

    One thread owns one unordered pair ``{i, sigma(i)}`` and fixed points of
    ``sigma`` get no threads: launch level ``t`` enumerates the pairs whose
    lowest transposition with differing bits is pair ``t`` (see the kernel
    comment), so the levels partition the non-fixed indices and the whole
    permutation is a single pass over at most half the state vector.
    """
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    pairs = check_swapped_bits(list(swapped_bits)[: int(n_swapped_bits)],
                               n_index_bits)
    mask_mask, mask_value = swap_mask_and_value(
        list(mask_bit_string or ())[: int(mask_len)],
        list(mask_ordering or ())[: int(mask_len)], n_index_bits)

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        if not pairs:
            return sv
        fn = kernel(f"swap_index_bits<{elem_type(dtype)}>")
        pa = ints_struct([a for a, _ in pairs])
        pb = ints_struct([b for _, b in pairs])
        for level, (a, b) in enumerate(pairs):
            fixed = [pb_j for _, pb_j in pairs[:level]] + [a, b]
            plan = IndexPlan(n_index_bits, fixed, 1 << b)
            blocks, threads = grid_1d(plan.n_groups, _TPB)
            fn((blocks,), (threads,),
               (d, *plan.args(), pa, pb, np.int32(len(pairs)),
                np.int32(level), np.int64(mask_mask), np.int64(mask_value),
                np.int64(plan.n_groups)))
    return sv


# =====================================================================
# expectation
# =====================================================================

def compute_expectation_get_workspace_size(
    handle, sv_data_type, n_index_bits, matrix, matrix_data_type, layout,
    n_basis_bits, compute_type,
):
    """``custatevecComputeExpectationGetWorkspaceSize`` -> 0 (see apply_matrix)."""
    if int(n_basis_bits) > MAX_TARGETS:
        raise ValueError(
            f"bluesv supports at most {MAX_TARGETS} basis bits, "
            f"got {n_basis_bits}")
    return 0


def compute_expectation(
    handle, sv, sv_data_type, n_index_bits, expectation_value,
    expectation_data_type, matrix, matrix_data_type, layout, basis_bits,
    n_basis_bits, compute_type, extra_workspace=0,
    extra_workspace_size_in_bytes=0,
):
    """``custatevecComputeExpectation`` -> ``(value, residual_norm)``.

    Reuses the apply_matrix gather machinery: each block stages a tile of 2^k
    amplitude groups in shared memory, forms ``conj(v) . (M v)`` and reduces
    into an fp64 complex block partial.  ``residual_norm`` is documented as
    unavailable in 1.6.0; we return ``0.0``.
    """
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    k = int(n_basis_bits)
    if k == 0:
        raise ValueError("at least one basis bit is required")
    if k > MAX_TARGETS:
        raise ValueError(
            f"bluesv supports at most {MAX_TARGETS} basis bits, got {k}")
    dim = 1 << k
    basis_bits = list(basis_bits)[:k]

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        basis_bits = check_bits(basis_bits, n_index_bits, "basis_bits")
        mat = _prepare_matrix(h, matrix, dim, layout, 0, dtype,
                              matrix_data_type, compute_type)
        plan = IndexPlan(n_index_bits, basis_bits)
        toff = h.upload(target_offsets(basis_bits))
        tpg = min(dim, 64)
        gpb = max(1, 256 // tpg)
        blocks = int((plan.n_groups + gpb - 1) // gpb)
        partials = h.scratch(2 * blocks, np.float64)
        shared = gpb * dim * dtype.itemsize + _shared_scratch()
        kernel(f"expect_dense<{elem_type(dtype)}>")(
            (blocks,), (tpg, gpb),
            (d, mat, toff, *plan.args()[:2], np.int32(dim),
             np.int64(plan.n_groups), partials),
            shared_mem=shared)
        tot = cp.asnumpy(partials.reshape(blocks, 2).sum(axis=0))
    value = complex(float(tot[0]), float(tot[1]))
    if expectation_value is not None and not (
            isinstance(expectation_value, int) and expectation_value == 0):
        host_array(expectation_value, 1, np.complex128)[0] = value
    return value, 0.0


def compute_expectations_on_pauli_basis(
    handle, sv, sv_data_type, n_index_bits, expectation_values,
    pauli_operators_array, n_pauli_operator_arrays, basis_bits_array,
    n_basis_bits_array,
):
    """``custatevecComputeExpectationsOnPauliBasis`` -> one real value per string."""
    h = get_handle(handle)
    dtype = _dtype(sv_data_type)
    n_ops = int(n_pauli_operator_arrays)
    out = np.zeros(n_ops, dtype=np.float64)
    n = 1 << int(n_index_bits)

    with h.use():
        d = device_sv(sv, n_index_bits, dtype)
        blocks = max(1, min((n + _TPB - 1) // _TPB, _MAX_RED_BLOCKS))
        partials = h.scratch(blocks, np.float64)
        fn = kernel(f"expect_pauli<{elem_type(dtype)}>")
        for i in range(n_ops):
            paulis = [Pauli(p) for p in pauli_operators_array[i]]
            bits = check_bits(list(basis_bits_array[i])[:
                                                        int(n_basis_bits_array[i])],
                              n_index_bits, "basis_bits")
            if len(paulis) != len(bits):
                raise ValueError(
                    "pauli operators and basis bits must have equal length")
            xmask, ymask, zmask, ny = _pauli_masks(paulis, bits)
            fn((blocks,), (_TPB,),
               (d, np.int64(n), np.int64(xmask), np.int64(ymask),
                np.int64(zmask), np.int32(ny), partials),
               shared_mem=_shared_scratch())
            out[i] = float(partials.sum())
    if expectation_values is not None:
        host_array(expectation_values, n_ops, np.float64)[:] = out
    return out


# =====================================================================
# sampler
# =====================================================================

class _Sampler:
    __slots__ = ("sv", "dtype", "n_index_bits", "n_max_shots", "cum",
                 "squared_norm", "n_blocks", "full", "owned", "rnd_dev",
                 "out_dev")

    def __init__(self, sv, dtype, n_index_bits, n_max_shots):
        self.sv = sv
        self.dtype = dtype
        self.n_index_bits = int(n_index_bits)
        self.n_max_shots = int(n_max_shots)
        self.full = self.n_index_bits < _SAMPLER_FULL_MAX_BITS
        self.cum = None
        self.squared_norm = None
        self.n_blocks = 0
        self.owned = None
        # per-sampler shot buffers, reused across ``sampler_sample`` calls
        # (the bump allocator would rebuild the CuPy view every call, ~8 us
        # each, and the benchmark calls sample in a tight loop)
        self.rnd_dev = None
        self.out_dev = None

    def shot_buffers(self, n_shots):
        size = max(int(n_shots), 1)
        if self.rnd_dev is None or self.rnd_dev.size != size:
            self.rnd_dev = cp.empty(size, dtype=cp.float64)
            self.out_dev = cp.empty(size, dtype=cp.int64)
        return self.rnd_dev, self.out_dev


_SAMPLERS = {}
_SAMPLER_IDS = [0]


def sampler_create(handle, sv, sv_data_type, n_index_bits, n_max_shots):
    """``custatevecSamplerCreate`` -> ``(sampler, extra_workspace_size)``.

    The extra-workspace size reproduces the real library's measured grid
    (README): ``8 * 2**n + 128`` below 18 index bits (a full fp64 cumulative
    array) and ``8 * 2**(n-10) + 128`` at or above it (per-1024-amplitude block
    sums).  It depends on ``n_index_bits`` only, never on ``n_max_shots``.
    """
    dtype = _dtype(sv_data_type)
    n = int(n_index_bits)
    s = _Sampler(sv, dtype, n, n_max_shots)
    size = 8 * (1 << (n if n < _SAMPLER_FULL_MAX_BITS else n - 10)) + 128
    _SAMPLER_IDS[0] += 1
    sid = _SAMPLER_IDS[0]
    _SAMPLERS[sid] = s
    return sid, size


def _sampler(sampler):
    try:
        return _SAMPLERS[int(sampler)]
    except KeyError:
        raise ValueError(f"invalid bluesv sampler {sampler!r}") from None


def sampler_preprocess(handle, sampler, extra_workspace,
                       extra_workspace_size_in_bytes):
    """``custatevecSamplerPreprocess``: build the cumulative distribution.

    ``n < 18``: a full fp64 cumulative array over the linear index.
    ``n >= 18``: per-1024-amplitude block sums, prefix-summed; the fine scan
    inside the selected block happens at sample time.  Both are normalized by
    the total squared norm, so the state vector need not be normalized.
    """
    h = get_handle(handle)
    s = _sampler(sampler)
    n = s.n_index_bits
    with h.use():
        d = device_sv(s.sv, n, s.dtype)
        if s.full:
            size = 1 << n
            # TODO(M3): cp.cumsum allocates a full 2^n fp64 temporary outside
            # the caller's workspace.  A device scan writing straight into the
            # workspace would halve the preprocess footprint.
            cum = _workspace_view(s, extra_workspace,
                                  extra_workspace_size_in_bytes, size)
            blocks, threads = grid_1d(size, _TPB)
            kernel(f"abs2_array<{elem_type(s.dtype)}>")(
                (blocks,), (threads,), (d, cum, np.int64(size)))
            scan = cp.cumsum(cum)
            # ``divide(..., out=cum)`` by a *device* scalar: one kernel, no
            # temporary, and no host synchronization -- the squared norm is
            # read back once, at the end, instead of splitting the launch
            # sequence in two with the GPU idle in between.
            cp.divide(scan, scan[-1:], out=cum)
            s.cum = cum
            s.squared_norm = float(scan[-1])
        else:
            n_blocks = 1 << (n - 10)
            cum = _workspace_view(s, extra_workspace,
                                  extra_workspace_size_in_bytes, n_blocks)
            block_sums = h.scratch(n_blocks, np.float64)
            # one warp per 1024-amplitude block, grid-strided
            blocks, threads = grid_1d(n_blocks * 32, _TPB, max_blocks=4096)
            kernel(f"sampler_block_sums<{elem_type(s.dtype)}>")(
                (blocks,), (threads,), (d, block_sums, np.int64(n_blocks)))
            scan = cp.cumsum(block_sums)
            cp.divide(scan, scan[-1:], out=cum)
            s.cum = cum
            s.n_blocks = n_blocks
            s.squared_norm = float(scan[-1])
    return s.squared_norm


def _workspace_view(s, ptr, size, n_doubles):
    """fp64 view of the caller's extra workspace (or a sampler-owned fallback).

    The fallback deliberately does *not* come from the handle's bump allocator:
    the cumulative distribution has to survive until ``sampler_sample``, and
    the allocator is reset at the start of every call.
    """
    need = n_doubles * 8
    if _is_null(ptr) or int(size) < need:
        s.owned = cp.empty(n_doubles, dtype=cp.float64)
        return s.owned
    mem = cp.cuda.UnownedMemory(int(ptr), need, None)
    return cp.ndarray((n_doubles,), dtype=cp.float64,
                      memptr=cp.cuda.MemoryPointer(mem, 0))


def sampler_get_squared_norm(handle, sampler):
    """``custatevecSamplerGetSquaredNorm``."""
    s = _sampler(sampler)
    if s.squared_norm is None:
        raise RuntimeError("sampler_preprocess must be called first")
    return s.squared_norm


def sampler_sample(handle, sampler, bit_strings, bit_ordering,
                   bit_string_len, randnums, n_shots, output):
    """``custatevecSamplerSample``: one packed int64 bit string per randnum."""
    h = get_handle(handle)
    s = _sampler(sampler)
    if s.cum is None:
        raise RuntimeError("sampler_preprocess must be called first")
    bit_ordering = check_bits(list(bit_ordering)[: int(bit_string_len)],
                              s.n_index_bits, "bit_ordering")
    rnd = np.ascontiguousarray(randnums, dtype=np.float64).reshape(-1)[
        : int(n_shots)]
    if rnd.size > s.n_max_shots:
        raise ValueError("number of shots exceeds n_max_shots")
    if np.any(rnd < 0.0) or np.any(rnd >= 1.0):
        raise ValueError("randnums must be in [0, 1)")

    with h.use():
        dev_rnd, out = s.shot_buffers(rnd.size)
        if rnd.size:
            dev_rnd.set(rnd)
        blocks, threads = grid_1d(max(rnd.size, 1), 128, max_blocks=2 ** 31 - 1)
        bo = ints_struct(bit_ordering)
        if s.full:
            kernel("sample_full")(
                (blocks,), (threads,),
                (s.cum, np.int64(1 << s.n_index_bits), dev_rnd,
                 np.int32(rnd.size), bo, np.int32(len(bit_ordering)), out))
        else:
            d = device_sv(s.sv, s.n_index_bits, s.dtype)
            # sample_block puts a whole warp on one shot
            wblocks, wthreads = grid_1d(max(rnd.size, 1) * 32, 128,
                                        max_blocks=2 ** 31 - 1)
            kernel(f"sample_block<{elem_type(s.dtype)}>")(
                (wblocks,), (wthreads,),
                (d, s.cum, np.int64(s.n_blocks),
                 np.float64(s.squared_norm), dev_rnd, np.int32(rnd.size),
                 bo, np.int32(len(bit_ordering)), out))
        res = out[: rnd.size]
        if SamplerOutput(output) == SamplerOutput.ASCENDING_ORDER:
            res = cp.sort(res)
        host = cp.asnumpy(res)
    if bit_strings is not None:
        host_array(bit_strings, host.size, np.int64)[:] = host
    return host


def sampler_destroy(sampler):
    """``custatevecSamplerDestroy``."""
    _SAMPLERS.pop(int(sampler), None)
