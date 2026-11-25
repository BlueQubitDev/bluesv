"""``CpuStateVec`` -- the bluesv CPU engine behind the same NumPy-facing
signatures as :class:`bluesv.tests.realsv.RealStateVec` /
:class:`bluesv.gpu.npwrap.BlueStateVec`.

Only the hot op (``apply_matrix``, and its batched form ``apply_records``)
runs a fast kernel; everything else delegates to :mod:`bluesv.ref`, so the
class is complete and differential-testable from day one, and every op keeps
its proof as it is later optimized.

The hot path is the C++ extension ``bluesv.cpu._native`` (built by
``pip install .`` via CMakeLists.txt, or ad hoc by
``src/bluesv/cpu/native/build.sh``), and it is the
only CPU engine.  The extension carries two instances of the same kernels, an
AVX-512 one and an AVX2+FMA one, and chooses at import: AVX-512 whenever the
CPU reports it, AVX2 otherwise, ``BLUESV_CPU_ISA=avx512|avx2`` forcing one
(docs/decisions/0005-cpu-avx2-second-build.md).  Importing this module raises
``ImportError`` when the extension is not built or the CPU lacks AVX2 with
FMA (docs/decisions/0004-remove-numba-cpu-kernels.md); :data:`ISA` names
the instance that runs.  Shapes the extension does not cover (k > 4 targets,
state vectors below 8 amplitudes, non-contiguous sv's) fall to
:mod:`bluesv.ref`; none of them is a hot path.

Precision policy: unlike ``ref`` (which always accumulates complex128 for
auditability), this engine computes in the state-vector dtype -- the same
contract as cuStateVec ``COMPUTE_32F``/``COMPUTE_64F`` and as the GPU engine.
"""

from __future__ import annotations

import numpy as np

from bluesv import ref
from bluesv.ref.apply import _check_sv, check_compute_type, matrix_from_buffer
from bluesv.ref.enums import ComputeType, MatrixLayout, SamplerOutput
from bluesv.ref.indexing import check_bits, normalize_controls

from .schedule import default_block_bits, schedule_runs

__all__ = ["CpuStateVec", "NATIVE", "ISA"]

_BUILD_HINT = (
    "bluesv.cpu is the C++ extension bluesv.cpu._native (AVX-512 or AVX2+FMA "
    "instance, chosen at import) and needs both a built extension "
    "(`pip install .` from the bluesv checkout, or src/bluesv/cpu/native/build.sh) "
    "and an x86-64 CPU with AVX2 and FMA; use bluesv.ref otherwise "
    "(docs/decisions/0004-remove-numba-cpu-kernels.md, "
    "docs/decisions/0005-cpu-avx2-second-build.md)")

#: the native extension module behind ``apply_matrix`` / ``apply_records``;
#: loading it *is* the import of this module
try:
    from . import _native as NATIVE
except ImportError as exc:
    if "BLUESV_CPU_ISA" in str(exc):
        # the extension loaded and rejected the override (ADR 0005 §4): not a
        # build problem, so pass its own message through without the hint
        raise ImportError(f"bluesv.cpu: {exc}") from exc
    raise ImportError(f"{_BUILD_HINT}: extension not built ({exc})") from exc
if not hasattr(NATIVE, "ISA"):  # a .so from before ADR 0005: rebuild it
    raise ImportError(f"{_BUILD_HINT}: extension predates ADR 0005 (no ISA "
                      "attribute); rebuild it with `pip install .`")
if NATIVE.ISA is None:
    raise ImportError(f"{_BUILD_HINT}: this CPU lacks AVX2 with FMA")

#: which instance of the kernels the extension chose at import: ``"avx512"``
#: or ``"avx2"`` (ADR 0005 §2, §4); callers log it, nothing dispatches on it
ISA = NATIVE.ISA

#: targets above this go to ``ref.apply_matrix`` (the fusion cap is 4, so the
#: extension's k <= 4 kernels cover every record the lowering produces)
_K_MAX_FAST = 4

#: state vectors below 2**20 amplitudes initialize via ``ref`` (NumPy is fine)
_INIT_PARALLEL_BITS = 20

#: the chosen instance's vector width in sv bits (3 / 2 for AVX-512, 2 / 1
#: for AVX2, per dtype); the kernels vectorize over this many low sv bits, so
#: the ``apply_run`` chunk floor follows from it -- a blocked chunk can be no
#: smaller, and neither can the sv (ADR 0005 §3: read from the extension,
#: not hardcoded)
_NATIVE_LOW_BITS = {np.dtype(np.complex64): int(NATIVE.LOW_BITS_C64),
                    np.dtype(np.complex128): int(NATIVE.LOW_BITS_C128)}


def _np_fill(sv, value):
    """Fill ``sv`` in place; used when the extension exports no ``fill``."""
    sv.fill(value)


class CpuStateVec:
    """Stateless engine object (kept for surface parity with the GPU wrappers,
    whose instances own a library handle)."""

    def close(self):
        pass

    # ---------------------------------------------------------------- gates
    def _prepare(self, sv, n_index_bits, matrix, layout, adjoint, targets,
                 controls, control_bit_values, compute_type):
        """Validate ``apply_matrix`` arguments and return them in kernel form:
        ``(sv, op, targets, controls, control_values)`` with ``op`` a
        C-contiguous, row-major, already-adjointed matrix in the sv dtype."""
        sv = _check_sv(sv, n_index_bits)
        targets = check_bits(targets, n_index_bits, "targets")
        k = len(targets)
        if k == 0:
            raise ValueError("at least one target is required")
        m = matrix_from_buffer(matrix, 1 << k, layout)
        check_compute_type(sv.dtype, m.dtype, compute_type)
        controls, control_values = normalize_controls(controls, control_bit_values)
        check_bits(controls, n_index_bits, "controls")
        if set(targets) & set(controls):
            raise ValueError("targets and controls must be disjoint")
        op = m.astype(sv.dtype, copy=False)
        if adjoint:
            op = op.conj().T
        return sv, np.ascontiguousarray(op), targets, controls, control_values

    def _apply_prepared(self, sv, n_index_bits, op, targets, controls,
                        control_values):
        """One full pass of a prepared record: the native kernel for the
        shapes it covers (1 <= k <= 4, n >= 3, C-contiguous sv), else
        ``ref.apply_matrix`` on the already-prepared row-major ``op``."""
        k = len(targets)
        if 1 <= k <= 4 and n_index_bits >= 3 and sv.flags.c_contiguous:
            NATIVE.apply_matrix(
                sv, n_index_bits, op, list(targets), list(controls),
                list(control_values))
            return sv
        return ref.apply_matrix(sv, n_index_bits, op, MatrixLayout.ROW, 0,
                                targets, controls, control_values)

    def apply_matrix(
        self, sv, n_index_bits, matrix, layout=MatrixLayout.ROW, adjoint=0,
        targets=(), controls=(), control_bit_values=None,
        compute_type=ComputeType.COMPUTE_DEFAULT,
    ):
        sv, op, targets, controls, control_values = self._prepare(
            sv, n_index_bits, matrix, layout, adjoint, targets, controls,
            control_bit_values, compute_type)
        if len(targets) > _K_MAX_FAST:
            return ref.apply_matrix(
                sv, n_index_bits, matrix, layout, adjoint, targets, controls,
                control_bit_values, compute_type,
            )
        return self._apply_prepared(
            sv, n_index_bits, op, targets, controls, control_values)

    def apply_records(self, sv, n_index_bits, records,
                      compute_type=ComputeType.COMPUTE_DEFAULT,
                      block_bits=None):
        """Apply a *sequence* of ``(matrix, targets, controls, control_values)``
        records -- the output of :func:`bluesv.lower.lower_circuit` -- in place.

        Each record is a row-major, non-adjoint ``apply_matrix``.  Records
        whose targets and controls all lie below ``block_bits`` (default
        :func:`default_block_bits`, clamped to ``n_index_bits``) are grouped
        by :func:`schedule_runs` and applied per L2-sized chunk of the sv by
        ``_native.apply_run``; the other records
        are full passes.  For sv's the extension does not take (n < 3,
        non-contiguous) this is a plain sequential loop.
        """
        prepared = []
        for matrix, targets, controls, values in records:
            sv, op, targets, controls, values = self._prepare(
                sv, n_index_bits, matrix, MatrixLayout.ROW, 0, targets,
                controls, values, compute_type)
            prepared.append((op, targets, controls, values))
        if not prepared:
            return _check_sv(sv, n_index_bits)

        low_bits = _NATIVE_LOW_BITS[sv.dtype]
        # the extension takes sv's of n >= 3 only (as ``apply_matrix``)
        blocked = (hasattr(NATIVE, "apply_run")
                   and sv.flags.c_contiguous and n_index_bits >= 3)
        if blocked:
            if block_bits is None:
                block_bits = default_block_bits(sv.dtype)
            block_bits = min(int(block_bits), n_index_bits)
            if block_bits < low_bits:
                raise ValueError(
                    f"block_bits must be >= {low_bits} for {sv.dtype}")
            is_low = [1 <= len(t) <= 4 and max(t + c) < block_bits
                      for _, t, c, _ in prepared]
            runs = schedule_runs(prepared, block_bits, is_low)
        else:
            runs = [("high", rec) for rec in prepared]

        for kind, payload in runs:
            if kind == "low":
                NATIVE.apply_run(sv, n_index_bits, block_bits, payload)
                continue
            op, targets, controls, values = payload
            self._apply_prepared(
                sv, n_index_bits, op, targets, controls, values)
        return sv

    def apply_generalized_permutation_matrix(
        self, sv, n_index_bits, permutation=None, diagonals=None, adjoint=0,
        targets=(), controls=(), control_bit_values=None,
    ):
        return ref.apply_generalized_permutation_matrix(
            sv, n_index_bits, permutation, diagonals, adjoint, targets,
            controls, control_bit_values,
        )

    def apply_pauli_rotation(
        self, sv, n_index_bits, theta, paulis=(), targets=(), controls=(),
        control_bit_values=None,
    ):
        return ref.apply_pauli_rotation(
            sv, n_index_bits, theta, paulis, targets, controls,
            control_bit_values,
        )

    # ---------------------------------------------------------- measurement
    def abs2sum_on_z_basis(self, sv, n_index_bits, get_parity0, get_parity1,
                           basis_bits):
        return ref.abs2sum_on_z_basis(
            sv, n_index_bits, get_parity0, get_parity1, basis_bits)

    def abs2sum_array(self, sv, n_index_bits, bit_ordering=(),
                      mask_bit_string=(), mask_ordering=()):
        return ref.abs2sum_array(
            sv, n_index_bits, bit_ordering, mask_bit_string, mask_ordering)

    def collapse_on_z_basis(self, sv, n_index_bits, parity, basis_bits, norm):
        return ref.collapse_on_z_basis(
            sv, n_index_bits, parity, basis_bits, norm)

    def collapse_by_bit_string(self, sv, n_index_bits, bit_string,
                               bit_ordering, norm):
        return ref.collapse_by_bit_string(
            sv, n_index_bits, bit_string, bit_ordering, norm)

    def measure_on_z_basis(self, sv, n_index_bits, basis_bits, randnum,
                           collapse):
        return ref.measure_on_z_basis(
            sv, n_index_bits, basis_bits, randnum, collapse)

    def batch_measure(self, sv, n_index_bits, bit_ordering, randnum, collapse):
        return ref.batch_measure(
            sv, n_index_bits, bit_ordering, randnum, collapse)

    # ---------------------------------------------------------- swap bits
    def swap_index_bits(self, sv, n_index_bits, swapped_bits,
                        mask_bit_string=(), mask_ordering=()):
        return ref.swap_index_bits(
            sv, n_index_bits, swapped_bits, mask_bit_string, mask_ordering)

    def multi_device_swap_index_bits(self, sv, n_global_index_bits,
                                     n_local_index_bits, swapped_bits,
                                     mask_bit_string=(), mask_ordering=(),
                                     device_network_type=1):
        n_global, n_local = int(n_global_index_bits), int(n_local_index_bits)
        subs = [sv[p << n_local:(p + 1) << n_local]
                for p in range(1 << n_global)]
        ref.multi_device_swap_index_bits(
            subs, n_global, n_local, swapped_bits, mask_bit_string,
            mask_ordering)
        return sv

    # -------------------------------------------------------------- sampler
    def sample(self, sv, n_index_bits, bit_ordering, randnums,
               output=SamplerOutput.RANDNUM_ORDER):
        randnums = np.asarray(randnums, dtype=np.float64).reshape(-1)
        sampler = ref.Sampler(sv, n_index_bits, max(len(randnums), 1))
        sampler.preprocess()
        return sampler.sample(bit_ordering, randnums, output)

    def sampler_squared_norm(self, sv, n_index_bits):
        return ref.Sampler(sv, n_index_bits, 1).preprocess().get_squared_norm()

    # ---------------------------------------------------------- expectation
    def compute_expectation(self, sv, n_index_bits, matrix,
                            layout=MatrixLayout.ROW, basis_bits=(),
                            compute_type=ComputeType.COMPUTE_DEFAULT):
        return ref.compute_expectation(
            sv, n_index_bits, matrix, layout, basis_bits, compute_type)

    def compute_expectations_on_pauli_basis(self, sv, n_index_bits,
                                            pauli_operators_array,
                                            basis_bits_array):
        return ref.compute_expectations_on_pauli_basis(
            sv, n_index_bits, pauli_operators_array, basis_bits_array)

    # ------------------------------------------------------------------ init
    def initialize_state_vector(self, sv, n_index_bits, sv_type):
        sv = np.asarray(sv)
        if sv.size < (1 << _INIT_PARALLEL_BITS):
            return ref.initialize_state_vector(sv, n_index_bits, sv_type)
        dim = 1 << n_index_bits
        if sv.size != dim:
            raise ValueError("state vector size does not match n_index_bits")
        sv_type = ref.StateVectorType(sv_type)
        fill = NATIVE.fill if hasattr(NATIVE, "fill") else _np_fill
        if sv_type == ref.StateVectorType.UNIFORM:
            fill(sv, sv.dtype.type(1.0 / np.sqrt(dim)))
            return sv
        fill(sv, sv.dtype.type(0))
        if sv_type == ref.StateVectorType.ZERO:
            sv[0] = 1
        elif sv_type == ref.StateVectorType.GHZ:
            amp = 1.0 / np.sqrt(2.0)
            sv[0] = amp
            sv[dim - 1] = amp
        elif sv_type == ref.StateVectorType.W:
            amp = 1.0 / np.sqrt(n_index_bits)
            for q in range(n_index_bits):
                sv[1 << q] = amp
        return sv

    # -------------------------------------------------------- workspace query
    def apply_matrix_workspace_size(self, sv_dtype, n_index_bits, matrix,
                                    layout, adjoint, n_targets, n_controls,
                                    compute_type):
        return 0

    def gen_perm_workspace_size(self, sv_dtype, n_index_bits, permutation,
                                diagonals, targets, n_controls):
        return 0
