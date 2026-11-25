"""Reference semantics for expectation values."""

from __future__ import annotations

import numpy as np

from .apply import check_compute_type, matrix_from_buffer
from .enums import ComputeType, MatrixLayout, Pauli
from .indexing import check_bits, group_indices

__all__ = ["compute_expectation", "compute_expectations_on_pauli_basis"]

_ACC = np.complex128


def compute_expectation(
    sv,
    n_index_bits,
    matrix,
    layout=MatrixLayout.ROW,
    basis_bits=(),
    compute_type=ComputeType.COMPUTE_DEFAULT,
):
    """``custatevecComputeExpectation`` -> ``(expectation_value, residual_norm)``.

    ``basis_bits[0]`` is the LSB of the matrix row/column index, same as
    ``targets`` in :func:`~bluesv.ref.apply.apply_matrix`.  The value returned
    is ``<psi|A|psi>`` and is **not** forced real: for a non-Hermitian ``A``
    the imaginary part is returned as-is.

    ``residual_norm`` is documented by NVIDIA as "not available in this
    version" -- real cuStateVec 1.6.0 leaves the output argument untouched
    (it reads back as uninitialized memory).  We return ``0.0`` and no test
    compares it against the real library.
    """
    sv = np.asarray(sv)
    basis_bits = check_bits(basis_bits, n_index_bits, "basis_bits")
    k = len(basis_bits)
    if k == 0:
        raise ValueError("at least one basis bit is required")
    dim = 1 << k
    m = matrix_from_buffer(matrix, dim, layout)
    check_compute_type(sv.dtype, m.dtype, compute_type)
    m = m.astype(_ACC, copy=False)

    grp = group_indices(n_index_bits, basis_bits)
    block = sv[grp].astype(_ACC, copy=False)  # (n_groups, dim)
    value = complex(np.sum(np.conj(block) * (block @ m.T)))
    return value, 0.0


_PAULI_MATRICES = {
    Pauli.I: np.eye(2, dtype=_ACC),
    Pauli.X: np.array([[0, 1], [1, 0]], dtype=_ACC),
    Pauli.Y: np.array([[0, -1j], [1j, 0]], dtype=_ACC),
    Pauli.Z: np.array([[1, 0], [0, -1]], dtype=_ACC),
}


def compute_expectations_on_pauli_basis(
    sv, n_index_bits, pauli_operators_array, basis_bits_array
):
    """``custatevecComputeExpectationsOnPauliBasis`` -> float64 array.

    One real expectation value per Pauli string.  ``Pauli.I`` entries act
    trivially; an all-identity string yields the squared norm of ``sv``.
    """
    sv = np.asarray(sv).astype(_ACC, copy=False)
    if len(pauli_operators_array) != len(basis_bits_array):
        raise ValueError("pauli_operators_array and basis_bits_array must be same length")
    idx = np.arange(1 << n_index_bits, dtype=np.int64)
    out = np.zeros(len(pauli_operators_array), dtype=np.float64)

    for n_op, (paulis, bits) in enumerate(zip(pauli_operators_array, basis_bits_array)):
        paulis = [Pauli(p) for p in paulis]
        bits = check_bits(bits, n_index_bits, "basis_bits")
        if len(paulis) != len(bits):
            raise ValueError("pauli operators and basis bits must have equal length")
        xor_mask = 0
        coeff = np.ones(idx.size, dtype=_ACC)
        for p, t in zip(paulis, bits):
            bit = (idx >> np.int64(t)) & np.int64(1)
            if p == Pauli.I:
                continue
            if p == Pauli.X:
                xor_mask |= 1 << t
            elif p == Pauli.Y:
                xor_mask |= 1 << t
                coeff *= np.where(bit == 0, _ACC(-1j), _ACC(1j))
            elif p == Pauli.Z:
                coeff *= np.where(bit == 1, _ACC(-1.0), _ACC(1.0))
        applied = coeff * sv[idx ^ np.int64(xor_mask)]
        out[n_op] = float(np.real(np.vdot(sv, applied)))
    return out
