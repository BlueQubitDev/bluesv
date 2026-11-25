"""Property / end-to-end tests (plan section 7).

These do not target one API each; they check that composing the reference ops
reproduces states with known closed forms, and that the real library agrees.
"""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import MatrixLayout, StateVectorType

from .conftest import (
    DTYPES,
    assert_close,
    default_compute_type,
    random_state,
    random_targets_controls,
    random_unitary,
    rng_for,
)

H = np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)
X = np.array([[0, 1], [1, 0]], dtype=np.complex128)


@pytest.mark.parametrize("dtype", DTYPES)
def test_unitary_gates_preserve_norm(real, dtype):
    rng = rng_for("norm-preservation", dtype)
    n = 12
    sv = random_state(rng, n, dtype)
    ct = default_compute_type(dtype)
    for k in (1, 2, 3, 4):
        u = random_unitary(rng, 1 << k, dtype)
        targets, controls, values = random_targets_controls(rng, n, k, 1)
        ref.apply_matrix(sv, n, u, MatrixLayout.ROW, 0, targets, controls, values, ct)
        np.testing.assert_allclose(np.linalg.norm(sv), 1.0, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("n", [3, 5, 8])
def test_ghz_circuit_matches_initialize_ghz(real, n):
    """H on qubit 0 then a CNOT ladder reproduces StateVectorType.GHZ."""
    dtype = np.complex128
    sv = np.zeros(1 << n, dtype=dtype)
    ref.initialize_state_vector(sv, n, StateVectorType.ZERO)
    ref.apply_matrix(sv, n, H, MatrixLayout.ROW, 0, [0])
    for q in range(1, n):
        ref.apply_matrix(sv, n, X, MatrixLayout.ROW, 0, [q], [q - 1], [1])

    expected = np.zeros(1 << n, dtype=dtype)
    ref.initialize_state_vector(expected, n, StateVectorType.GHZ)
    np.testing.assert_allclose(sv, expected, atol=1e-13)

    sv_real = np.zeros(1 << n, dtype=dtype)
    real.initialize_state_vector(sv_real, n, StateVectorType.ZERO)
    real.apply_matrix(sv_real, n, H, MatrixLayout.ROW, 0, [0])
    for q in range(1, n):
        real.apply_matrix(sv_real, n, X, MatrixLayout.ROW, 0, [q], [q - 1], [1])
    assert_close(sv_real, expected, dtype)


@pytest.mark.parametrize("n", [3, 4, 6])
def test_qft_matches_closed_form(real, n):
    """A textbook QFT circuit (H + controlled phase, then bit reversal)."""
    dtype = np.complex128
    dim = 1 << n
    rng = rng_for("qft", n)
    sv0 = random_state(rng, n, dtype)

    def run(api, sv):
        for q in reversed(range(n)):
            api.apply_matrix(sv, n, H, MatrixLayout.ROW, 0, [q])
            for c in reversed(range(q)):
                angle = np.pi / (1 << (q - c))
                phase = np.diag([1.0, np.exp(1j * angle)]).astype(np.complex128)
                api.apply_matrix(sv, n, phase, MatrixLayout.ROW, 0, [q], [c], [1])
        return sv

    got = run(ref, sv0.copy())
    # closed form: F[j, k] = exp(2*pi*i*j*k/dim)/sqrt(dim), with the standard
    # QFT circuit leaving the output bit-reversed.
    j = np.arange(dim)
    f = np.exp(2j * np.pi * np.outer(j, j) / dim) / np.sqrt(dim)
    expected = f @ sv0

    def bit_reverse(idx):
        out = 0
        for b in range(n):
            out |= ((idx >> b) & 1) << (n - 1 - b)
        return out

    perm = np.array([bit_reverse(i) for i in range(dim)])
    np.testing.assert_allclose(got[perm], expected, atol=1e-12)
    assert_close(run(real, sv0.copy()), got, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_collapse_then_abs2sum_is_consistent(real, dtype):
    """After a measurement collapse, the measured marginal is a delta."""
    rng = rng_for("collapse-consistency", dtype)
    n = 12
    sv = random_state(rng, n, dtype)
    bit_ordering = [1, 5, 8]
    bits = ref.batch_measure(sv, n, bit_ordering, 0.42,
                             ref.CollapseOp.NORMALIZE_AND_ZERO)
    marginal = ref.abs2sum_array(sv, n, bit_ordering)
    k = sum(b << i for i, b in enumerate(bits))
    np.testing.assert_allclose(marginal[k], 1.0, rtol=1e-6, atol=1e-6)
    assert np.all(np.delete(marginal, k) < 1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pauli_expectation_of_computational_basis_state(real, dtype):
    """<0...0| Z_q |0...0> == 1 and <0...0| X_q |0...0> == 0."""
    n = 8
    sv = np.zeros(1 << n, dtype=dtype)
    ref.initialize_state_vector(sv, n, StateVectorType.ZERO)
    got = ref.compute_expectations_on_pauli_basis(
        sv, n, [[ref.Pauli.Z], [ref.Pauli.X], [ref.Pauli.Y]], [[3], [3], [3]])
    want = real.compute_expectations_on_pauli_basis(
        sv, n, [[ref.Pauli.Z], [ref.Pauli.X], [ref.Pauli.Y]], [[3], [3], [3]])
    np.testing.assert_allclose(got, [1.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(got, want, atol=1e-6)
