"""Differential tests: bluesv.ref.apply_matrix vs real cuStateVec."""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import ComputeType, MatrixLayout

from .conftest import (
    DTYPES,
    LAYOUTS,
    assert_close,
    default_compute_type,
    random_state,
    random_targets_controls,
    random_unitary,
    rng_for,
)

N_QUBITS = [10, 12, 14, 16]


@pytest.mark.parametrize("n_targets", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("n_controls", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("adjoint", [0, 1])
def test_apply_matrix_random(real, n_targets, n_controls, dtype, layout, adjoint):
    rng = rng_for("apply_matrix", n_targets, n_controls, dtype, layout, adjoint)
    n = int(rng.choice(N_QUBITS))
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << n_targets, dtype)
    targets, controls, values = random_targets_controls(rng, n, n_targets, n_controls)
    ct = default_compute_type(dtype)

    got = ref.apply_matrix(sv0.copy(), n, u, layout, adjoint, targets,
                           controls, values, ct)
    want = real.apply_matrix(sv0.copy(), n, u, layout, adjoint, targets,
                             controls, values, ct)
    assert_close(got, want, dtype, f"n={n} t={targets} c={controls}={values}")


@pytest.mark.parametrize("n_targets", [1, 3, 5])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_apply_matrix_c128_matrix_on_c64_sv(real, n_targets, layout):
    """The matrix may be higher precision than the state vector."""
    rng = rng_for("mixed", n_targets, layout)
    n, dtype = 12, np.complex64
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << n_targets, np.complex128)
    targets, controls, values = random_targets_controls(rng, n, n_targets, 2)
    ct = ComputeType.COMPUTE_32F
    got = ref.apply_matrix(sv0.copy(), n, u, layout, 0, targets, controls, values, ct)
    want = real.apply_matrix(sv0.copy(), n, u, layout, 0, targets, controls, values, ct)
    assert_close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
@pytest.mark.parametrize("n_targets", [1, 2, 4])
def test_apply_matrix_non_unitary(real, dtype, n_targets):
    """cuStateVec applies GENERAL matrices too -- no unitarity assumption."""
    rng = rng_for("nonunitary", dtype, n_targets)
    n = 12
    sv0 = random_state(rng, n, dtype)
    dim = 1 << n_targets
    m = (rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))).astype(dtype)
    targets, _, _ = random_targets_controls(rng, n, n_targets, 0)
    ct = default_compute_type(dtype)
    got = ref.apply_matrix(sv0.copy(), n, m, MatrixLayout.ROW, 0, targets,
                           (), None, ct)
    want = real.apply_matrix(sv0.copy(), n, m, MatrixLayout.ROW, 0, targets,
                             (), None, ct)
    assert_close(got, want, dtype)


@pytest.mark.parametrize("dtype", DTYPES)
def test_apply_matrix_anti_controls(real, dtype):
    """control_bit_values == 0 means anti-control (verified explicitly)."""
    rng = rng_for("anticontrol", dtype)
    n = 10
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 2, dtype)
    ct = default_compute_type(dtype)
    for values in ([0, 0], [0, 1], [1, 0], [1, 1]):
        got = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [3],
                               [5, 1], values, ct)
        want = real.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [3],
                                 [5, 1], values, ct)
        assert_close(got, want, dtype, f"control values {values}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_target_order_matters(real, dtype):
    """targets[0] is the LSB of the matrix index: permuting targets changes the result."""
    rng = rng_for("targetorder", dtype)
    n = 10
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 4, dtype)
    ct = default_compute_type(dtype)
    a = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [2, 5], (), None, ct)
    b = ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [5, 2], (), None, ct)
    assert not np.allclose(a, b)
    assert_close(a, real.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0,
                                      [2, 5], (), None, ct), dtype)
    assert_close(b, real.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0,
                                      [5, 2], (), None, ct), dtype)


@pytest.mark.parametrize("n_targets", [1, 2, 3])
def test_adjoint_round_trip(n_targets):
    """Property: apply(U^dagger) . apply(U) == identity (reference-only)."""
    rng = rng_for("roundtrip", n_targets)
    n, dtype = 12, np.complex128
    sv0 = random_state(rng, n, dtype)
    u = random_unitary(rng, 1 << n_targets, dtype)
    targets, controls, values = random_targets_controls(rng, n, n_targets, 2)
    sv = sv0.copy()
    ref.apply_matrix(sv, n, u, MatrixLayout.ROW, 0, targets, controls, values)
    ref.apply_matrix(sv, n, u, MatrixLayout.ROW, 1, targets, controls, values)
    np.testing.assert_allclose(sv, sv0, atol=1e-12)


@pytest.mark.parametrize(
    "sv_dtype,matrix_dtype,compute_type,legal",
    [
        (np.complex64, np.complex64, ComputeType.COMPUTE_DEFAULT, True),
        (np.complex64, np.complex64, ComputeType.COMPUTE_32F, True),
        (np.complex64, np.complex64, ComputeType.COMPUTE_64F, False),
        (np.complex64, np.complex128, ComputeType.COMPUTE_32F, True),
        (np.complex128, np.complex64, ComputeType.COMPUTE_64F, False),
        (np.complex128, np.complex128, ComputeType.COMPUTE_32F, False),
        (np.complex128, np.complex128, ComputeType.COMPUTE_64F, True),
        (np.complex128, np.complex128, ComputeType.COMPUTE_DEFAULT, True),
    ],
)
def test_compute_type_matrix_type_validity(real, sv_dtype, matrix_dtype,
                                           compute_type, legal):
    """The reference model rejects exactly the combinations real cuStateVec rejects."""
    rng = rng_for("validity", sv_dtype, matrix_dtype, compute_type)
    n = 8
    sv0 = random_state(rng, n, sv_dtype)
    u = random_unitary(rng, 2, matrix_dtype)

    def run_real():
        real.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [0], (), None,
                          compute_type)

    def run_ref():
        ref.apply_matrix(sv0.copy(), n, u, MatrixLayout.ROW, 0, [0], (), None,
                         compute_type)

    if legal:
        run_real()
        run_ref()
    else:
        with pytest.raises(Exception):
            run_real()
        with pytest.raises(ValueError):
            run_ref()
