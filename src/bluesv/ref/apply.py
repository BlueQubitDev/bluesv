"""Reference semantics for the gate-application ops.

``apply_matrix``, ``apply_generalized_permutation_matrix``, ``apply_pauli_rotation``.

All ops are **in place** on ``sv`` (a 1-D NumPy array of ``complex64`` or
``complex128`` with ``2**n_index_bits`` entries), matching cuStateVec.
"""

from __future__ import annotations

import numpy as np

from .enums import ComputeType, MatrixLayout, Pauli
from .indexing import check_bits, control_mask_and_value, group_indices, normalize_controls

__all__ = [
    "matrix_from_buffer",
    "check_compute_type",
    "apply_matrix",
    "apply_generalized_permutation_matrix",
    "apply_pauli_rotation",
]

_ACC = np.complex128  # reference always accumulates in double precision


def _check_sv(sv, n_index_bits):
    sv = np.asarray(sv)
    if sv.dtype not in (np.complex64, np.complex128):
        raise TypeError(f"state vector must be complex64/complex128, got {sv.dtype}")
    if sv.ndim != 1 or sv.size != (1 << n_index_bits):
        raise ValueError(f"state vector must be 1-D with 2**{n_index_bits} entries")
    return sv


def matrix_from_buffer(matrix, dim, layout):
    """Interpret a caller matrix argument as a ``dim x dim`` logical matrix.

    ``matrix`` may be

    * a 1-D array: the raw buffer, read according to ``layout``
      (ROW = row-major, COL = column-major), or
    * a 2-D array: already the logical matrix (the round trip
      ``ravel(order) -> reshape(order)`` is the identity for both layouts).

    This mirrors real cuStateVec usage where one passes
    ``np.ascontiguousarray(M)`` with ``MatrixLayout.ROW`` or
    ``np.asfortranarray(M)`` with ``MatrixLayout.COL`` -- both denote the same
    logical ``M``.
    """
    layout = MatrixLayout(layout)
    order = "C" if layout == MatrixLayout.ROW else "F"
    a = np.asarray(matrix)
    if a.ndim == 2:
        buf = a.ravel(order=order)
    elif a.ndim == 1:
        buf = a
    else:
        raise ValueError("matrix must be 1-D (raw buffer) or 2-D (logical matrix)")
    if buf.size != dim * dim:
        raise ValueError(f"matrix must have {dim*dim} elements, got {buf.size}")
    return np.reshape(np.ascontiguousarray(buf), (dim, dim), order=order)


def check_compute_type(sv_dtype, matrix_dtype, compute_type):
    """Reject (sv, matrix, compute_type) triples that real cuStateVec rejects.

    Verified against cuStateVec 1.6.0:

    * C64 state vector: matrix may be C64 or C128; compute type must be
      DEFAULT or 32F (64F -> CUSTATEVEC_STATUS_INVALID_VALUE).
    * C128 state vector: matrix must be C128; compute type must be DEFAULT or
      64F (32F -> INVALID_VALUE).

    i.e. the matrix may be *higher* precision than the state vector but never
    lower, and the compute type must match the state-vector precision.
    """
    sv_dtype = np.dtype(sv_dtype)
    matrix_dtype = np.dtype(matrix_dtype)
    compute_type = ComputeType(compute_type)
    if sv_dtype == np.complex64:
        if matrix_dtype not in (np.dtype(np.complex64), np.dtype(np.complex128)):
            raise ValueError("matrix data type must be C64 or C128 for a C64 state vector")
        allowed = (ComputeType.COMPUTE_DEFAULT, ComputeType.COMPUTE_32F)
    elif sv_dtype == np.complex128:
        if matrix_dtype != np.dtype(np.complex128):
            raise ValueError("matrix data type must be C128 for a C128 state vector")
        allowed = (ComputeType.COMPUTE_DEFAULT, ComputeType.COMPUTE_64F)
    else:
        raise TypeError(f"unsupported state vector dtype {sv_dtype}")
    if compute_type not in allowed:
        raise ValueError(
            f"compute type {compute_type.name} is invalid for sv dtype {sv_dtype}"
        )
    return compute_type


def apply_matrix(
    sv,
    n_index_bits,
    matrix,
    layout=MatrixLayout.ROW,
    adjoint=0,
    targets=(),
    controls=(),
    control_bit_values=None,
    compute_type=ComputeType.COMPUTE_DEFAULT,
):
    """``custatevecApplyMatrix``: apply a 2^k x 2^k gate matrix in place.

    For every index whose control bits equal ``control_bit_values``, the 2^k
    amplitudes obtained by varying the target bits are gathered into a vector
    ``v`` (component ``s`` = target sub-index ``s``, ``targets[0]`` is the LSB),
    replaced by ``M v`` (``M^dagger v`` if ``adjoint``), and scattered back.
    """
    sv = _check_sv(sv, n_index_bits)
    targets = check_bits(targets, n_index_bits, "targets")
    k = len(targets)
    if k == 0:
        raise ValueError("at least one target is required")
    dim = 1 << k
    m = matrix_from_buffer(matrix, dim, layout)
    check_compute_type(sv.dtype, m.dtype, compute_type)
    m = m.astype(_ACC, copy=False)
    if adjoint:
        m = m.conj().T

    grp = group_indices(n_index_bits, targets, controls, control_bit_values)
    if grp.size == 0:
        return sv
    block = sv[grp].astype(_ACC, copy=False)  # (n_groups, dim)
    sv[grp] = (block @ m.T).astype(sv.dtype, copy=False)
    return sv


def _gen_perm_operator(permutation, diagonals, dim, adjoint):
    """Build the dense ``dim x dim`` generalized permutation matrix ``A = D P``.

    ``A[i, permutation[i]] = diagonals[i]`` (verified against real cuStateVec).
    A ``None`` permutation means identity; ``None`` diagonals means all ones.
    """
    if permutation is None:
        perm = np.arange(dim, dtype=np.int64)
    else:
        perm = np.asarray(permutation, dtype=np.int64).reshape(-1)
        if perm.size != dim:
            raise ValueError(f"permutation must have {dim} entries")
        if np.sort(perm).tolist() != list(range(dim)):
            raise ValueError("permutation must be a permutation of range(2**n_targets)")
    if diagonals is None:
        diag = np.ones(dim, dtype=_ACC)
    else:
        diag = np.asarray(diagonals).reshape(-1).astype(_ACC, copy=False)
        if diag.size != dim:
            raise ValueError(f"diagonals must have {dim} entries")
    a = np.zeros((dim, dim), dtype=_ACC)
    a[np.arange(dim), perm] = diag
    return a.conj().T if adjoint else a


def apply_generalized_permutation_matrix(
    sv,
    n_index_bits,
    permutation=None,
    diagonals=None,
    adjoint=0,
    targets=(),
    controls=(),
    control_bit_values=None,
):
    """``custatevecApplyGeneralizedPermutationMatrix``: apply ``A = D P``.

    Either factor may be omitted (``None``).  Semantics (verified):
    ``(A v)[i] = diagonals[i] * v[permutation[i]]``, i.e.
    ``A[i, permutation[i]] = diagonals[i]``.
    """
    sv = _check_sv(sv, n_index_bits)
    targets = check_bits(targets, n_index_bits, "targets")
    k = len(targets)
    if k == 0:
        raise ValueError("at least one target is required")
    if permutation is None and diagonals is None:
        raise ValueError("at least one of permutation / diagonals must be given")
    dim = 1 << k
    a = _gen_perm_operator(permutation, diagonals, dim, adjoint)

    grp = group_indices(n_index_bits, targets, controls, control_bit_values)
    if grp.size == 0:
        return sv
    block = sv[grp].astype(_ACC, copy=False)
    sv[grp] = (block @ a.T).astype(sv.dtype, copy=False)
    return sv


def apply_pauli_rotation(
    sv,
    n_index_bits,
    theta,
    paulis=(),
    targets=(),
    controls=(),
    control_bit_values=None,
):
    """``custatevecApplyPauliRotation``: apply ``exp(i * theta * P)``.

    ``P`` is the tensor product of ``paulis[j]`` acting on ``targets[j]``
    (``Pauli.I`` entries are allowed and act trivially).  The sign convention
    is **positive**: the applied operator is ``cos(theta) I + i sin(theta) P``
    (verified against real cuStateVec).  Callers that want the textbook
    ``R_P(angle) = exp(-i * angle/2 * P)`` therefore pass
    ``theta = -angle/2``.
    """
    sv = _check_sv(sv, n_index_bits)
    targets = check_bits(targets, n_index_bits, "targets")
    paulis = [Pauli(p) for p in paulis]
    if len(paulis) != len(targets):
        raise ValueError("paulis and targets must have the same length")
    controls, control_values = normalize_controls(controls, control_bit_values)
    check_bits(controls, n_index_bits, "controls")
    if set(targets) & set(controls):
        raise ValueError("targets and controls must be disjoint")

    n = 1 << n_index_bits
    idx = np.arange(n, dtype=np.int64)
    if controls:
        cmask, cval = control_mask_and_value(controls, control_values)
        active = (idx & np.int64(cmask)) == np.int64(cval)
    else:
        active = np.ones(n, dtype=bool)

    # P|i> contributions: P maps index i to i XOR xor_mask with a coefficient.
    xor_mask = 0
    coeff = np.ones(n, dtype=_ACC)
    for p, t in zip(paulis, targets):
        bit = (idx >> np.int64(t)) & np.int64(1)
        if p == Pauli.I:
            continue
        if p == Pauli.X:
            xor_mask |= 1 << t
        elif p == Pauli.Y:
            xor_mask |= 1 << t
            # Y|0> = i|1>, Y|1> = -i|0>  =>  <i|Y|j> = -i if bit_t(i)==0 else +i
            coeff *= np.where(bit == 0, _ACC(-1j), _ACC(1j))
        elif p == Pauli.Z:
            coeff *= np.where(bit == 1, _ACC(-1.0), _ACC(1.0))

    c, s = np.cos(float(theta)), np.sin(float(theta))
    src = sv.astype(_ACC, copy=True)
    partner = idx ^ np.int64(xor_mask)
    out = c * src + 1j * s * coeff * src[partner]
    sv[active] = out[active].astype(sv.dtype, copy=False)
    return sv
