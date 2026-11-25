"""Differential tests: compute_expectation / compute_expectations_on_pauli_basis."""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import MatrixLayout, Pauli

from .conftest import (
    DTYPES,
    LAYOUTS,
    default_compute_type,
    random_state,
    random_unitary,
    rng_for,
)

EXP_TOL = {
    np.dtype(np.complex64): dict(rtol=1e-5, atol=1e-5),
    np.dtype(np.complex128): dict(rtol=1e-12, atol=1e-12),
}


def _bits(rng, n, k):
    return [int(b) for b in rng.permutation(n)[:k]]


@pytest.mark.parametrize("n_basis_bits", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("dtype", DTYPES)
def test_compute_expectation_hermitian(real, n_basis_bits, layout, dtype):
    rng = rng_for("expect", n_basis_bits, layout, dtype)
    n = int(rng.choice([10, 12, 14]))
    sv = random_state(rng, n, dtype)
    dim = 1 << n_basis_bits
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    herm = ((a + a.conj().T) / 2).astype(
        np.complex128 if np.dtype(dtype) == np.complex128 else dtype)
    basis = _bits(rng, n, n_basis_bits)
    ct = default_compute_type(dtype)
    got, _ = ref.compute_expectation(sv, n, herm, layout, basis, ct)
    want, _ = real.compute_expectation(sv, n, herm, layout, basis, ct)
    np.testing.assert_allclose(got, want, **EXP_TOL[np.dtype(dtype)])
    np.testing.assert_allclose(np.imag(want), 0.0, atol=1e-5)


@pytest.mark.parametrize("n_basis_bits", [1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_compute_expectation_non_hermitian(real, n_basis_bits, dtype):
    """Non-Hermitian observables return a complex value verbatim."""
    rng = rng_for("expect-nonherm", n_basis_bits, dtype)
    n = 12
    sv = random_state(rng, n, dtype)
    dim = 1 << n_basis_bits
    m = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))).astype(
        np.complex128 if np.dtype(dtype) == np.complex128 else dtype)
    basis = _bits(rng, n, n_basis_bits)
    ct = default_compute_type(dtype)
    got, _ = ref.compute_expectation(sv, n, m, MatrixLayout.ROW, basis, ct)
    want, _ = real.compute_expectation(sv, n, m, MatrixLayout.ROW, basis, ct)
    np.testing.assert_allclose(got, want, **EXP_TOL[np.dtype(dtype)])
    assert abs(np.imag(want)) > 1e-6


def test_compute_expectation_basis_bit_order(real):
    """basis_bits[0] is the LSB of the matrix index (same as apply_matrix targets)."""
    rng = rng_for("expect-order")
    n, dtype = 10, np.complex128
    sv = random_state(rng, n, dtype)
    m = random_unitary(rng, 4, dtype)
    a, _ = real.compute_expectation(sv, n, m, MatrixLayout.ROW, [1, 6])
    b, _ = real.compute_expectation(sv, n, m, MatrixLayout.ROW, [6, 1])
    assert not np.isclose(a, b)
    np.testing.assert_allclose(
        ref.compute_expectation(sv, n, m, MatrixLayout.ROW, [1, 6])[0], a, atol=1e-12)
    np.testing.assert_allclose(
        ref.compute_expectation(sv, n, m, MatrixLayout.ROW, [6, 1])[0], b, atol=1e-12)


@pytest.mark.parametrize("n_strings", [1, 3, 8])
@pytest.mark.parametrize("dtype", DTYPES)
def test_compute_expectations_on_pauli_basis(real, n_strings, dtype):
    rng = rng_for("pauli-expect", n_strings, dtype)
    n = int(rng.choice([10, 12, 14]))
    sv = random_state(rng, n, dtype)
    paulis, bases = [], []
    for _ in range(n_strings):
        k = int(rng.integers(1, 5))
        paulis.append([int(p) for p in rng.integers(0, 4, size=k)])
        bases.append(_bits(rng, n, k))
    got = ref.compute_expectations_on_pauli_basis(sv, n, paulis, bases)
    want = real.compute_expectations_on_pauli_basis(sv, n, paulis, bases)
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pauli_expectation_all_identity(real, dtype):
    """An all-identity string yields the squared norm."""
    rng = rng_for("pauli-expect-id", dtype)
    n = 10
    sv = random_state(rng, n, dtype)
    got = ref.compute_expectations_on_pauli_basis(sv, n, [[Pauli.I]], [[3]])
    want = real.compute_expectations_on_pauli_basis(sv, n, [[Pauli.I]], [[3]])
    np.testing.assert_allclose(got, want, rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(got[0], 1.0, rtol=1e-6, atol=1e-6)


def test_pauli_expectation_matches_dense(real):
    """Cross-check the Pauli path against the dense compute_expectation path."""
    rng = rng_for("pauli-vs-dense")
    n, dtype = 12, np.complex128
    sv = random_state(rng, n, dtype)
    mats = {
        Pauli.I: np.eye(2, dtype=np.complex128),
        Pauli.X: np.array([[0, 1], [1, 0]], dtype=np.complex128),
        Pauli.Y: np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
        Pauli.Z: np.array([[1, 0], [0, -1]], dtype=np.complex128),
    }
    paulis = [Pauli.X, Pauli.Z, Pauli.Y]
    basis = [4, 1, 9]
    dense = np.array([[1]], dtype=np.complex128)
    for p in reversed(paulis):  # basis[0] is the LSB of the matrix index
        dense = np.kron(dense, mats[p])
    a = real.compute_expectations_on_pauli_basis(sv, n, [paulis], [basis])[0]
    b, _ = real.compute_expectation(sv, n, dense, MatrixLayout.ROW, basis)
    np.testing.assert_allclose(a, np.real(b), atol=1e-12)
