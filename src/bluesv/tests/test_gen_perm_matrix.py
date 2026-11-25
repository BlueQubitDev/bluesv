"""Differential tests: apply_generalized_permutation_matrix vs real cuStateVec."""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import MatrixLayout

from .conftest import (
    DTYPES,
    assert_close,
    default_compute_type,
    random_state,
    random_targets_controls,
    rng_for,
)


def _random_perm(rng, dim):
    return rng.permutation(dim).astype(np.int64)


def _random_diag(rng, dim, dtype):
    phases = rng.uniform(0, 2 * np.pi, size=dim)
    return np.exp(1j * phases).astype(dtype)


@pytest.mark.parametrize("n_targets", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("n_controls", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("adjoint", [0, 1])
@pytest.mark.parametrize("kind", ["both", "diag", "perm"])
def test_gen_perm_random(real, n_targets, n_controls, dtype, adjoint, kind):
    rng = rng_for("genperm", n_targets, n_controls, dtype, adjoint, kind)
    n = int(rng.choice([10, 12, 14]))
    dim = 1 << n_targets
    sv0 = random_state(rng, n, dtype)
    perm = _random_perm(rng, dim) if kind in ("both", "perm") else None
    diag = _random_diag(rng, dim, dtype) if kind in ("both", "diag") else None
    targets, controls, values = random_targets_controls(rng, n, n_targets, n_controls)

    got = ref.apply_generalized_permutation_matrix(
        sv0.copy(), n, perm, diag, adjoint, targets, controls, values)
    want = real.apply_generalized_permutation_matrix(
        sv0.copy(), n, perm, diag, adjoint, targets, controls, values)
    assert_close(got, want, dtype, f"kind={kind} t={targets} c={controls}={values}")


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_targets", [1, 2, 3])
def test_gen_perm_non_unitary_diagonal(real, dtype, n_targets):
    """Diagonal entries need not have unit modulus."""
    rng = rng_for("genperm-nonunit", dtype, n_targets)
    n, dim = 12, 1 << n_targets
    sv0 = random_state(rng, n, dtype)
    diag = (rng.normal(size=dim) + 1j * rng.normal(size=dim)).astype(dtype)
    perm = _random_perm(rng, dim)
    targets, _, _ = random_targets_controls(rng, n, n_targets, 0)
    got = ref.apply_generalized_permutation_matrix(
        sv0.copy(), n, perm, diag, 0, targets)
    want = real.apply_generalized_permutation_matrix(
        sv0.copy(), n, perm, diag, 0, targets)
    assert_close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_diagonal_path_equals_dense_path(real, dtype):
    """Property: pure-diagonal genperm == apply_matrix with the dense diagonal."""
    rng = rng_for("diag-vs-dense", dtype)
    n, n_targets = 12, 3
    dim = 1 << n_targets
    sv0 = random_state(rng, n, dtype)
    diag = _random_diag(rng, dim, dtype)
    targets, controls, values = random_targets_controls(rng, n, n_targets, 2)
    a = ref.apply_generalized_permutation_matrix(
        sv0.copy(), n, None, diag, 0, targets, controls, values)
    dense = np.diag(diag).astype(dtype)
    b = ref.apply_matrix(sv0.copy(), n, dense, MatrixLayout.ROW, 0, targets,
                         controls, values, default_compute_type(dtype))
    assert_close(a, b, dtype)
    c = real.apply_generalized_permutation_matrix(
        sv0.copy(), n, None, diag, 0, targets, controls, values)
    assert_close(a, c, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_gen_perm_equals_dense_matrix(real, dtype):
    """A = D P built densely must agree with the sparse path (pins A[i, perm[i]] = d[i])."""
    rng = rng_for("genperm-dense", dtype)
    n, n_targets = 12, 3
    dim = 1 << n_targets
    sv0 = random_state(rng, n, dtype)
    perm = _random_perm(rng, dim)
    diag = _random_diag(rng, dim, dtype)
    targets, _, _ = random_targets_controls(rng, n, n_targets, 0)
    dense = np.zeros((dim, dim), dtype=dtype)
    dense[np.arange(dim), perm] = diag
    a = real.apply_generalized_permutation_matrix(sv0.copy(), n, perm, diag, 0, targets)
    b = real.apply_matrix(sv0.copy(), n, dense, MatrixLayout.ROW, 0, targets,
                          (), None, default_compute_type(dtype))
    assert_close(a, b, dtype)
