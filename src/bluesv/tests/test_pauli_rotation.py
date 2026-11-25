"""Differential tests: apply_pauli_rotation vs real cuStateVec.

Pins the theta sign: cuStateVec applies ``exp(+i theta P)``.
"""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import MatrixLayout, Pauli

from .conftest import (
    DTYPES,
    assert_close,
    default_compute_type,
    random_state,
    random_targets_controls,
    rng_for,
)

_P = {
    Pauli.I: np.eye(2, dtype=np.complex128),
    Pauli.X: np.array([[0, 1], [1, 0]], dtype=np.complex128),
    Pauli.Y: np.array([[0, -1j], [1j, 0]], dtype=np.complex128),
    Pauli.Z: np.array([[1, 0], [0, -1]], dtype=np.complex128),
}


def dense_pauli(paulis, targets, n):
    ops = [_P[Pauli.I]] * n
    for p, t in zip(paulis, targets):
        ops[t] = _P[Pauli(p)]
    m = np.array([[1]], dtype=np.complex128)
    for q in range(n - 1, -1, -1):
        m = np.kron(m, ops[q])
    return m


@pytest.mark.parametrize("n_targets", [1, 2, 3, 4, 5, 6])
@pytest.mark.parametrize("n_controls", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_pauli_rotation_random(real, n_targets, n_controls, dtype):
    rng = rng_for("pauli", n_targets, n_controls, dtype)
    n = int(rng.choice([10, 12, 14]))
    sv0 = random_state(rng, n, dtype)
    paulis = [int(p) for p in rng.integers(0, 4, size=n_targets)]
    theta = float(rng.uniform(-np.pi, np.pi))
    targets, controls, values = random_targets_controls(rng, n, n_targets, n_controls)

    got = ref.apply_pauli_rotation(sv0.copy(), n, theta, paulis, targets,
                                   controls, values)
    want = real.apply_pauli_rotation(sv0.copy(), n, theta, paulis, targets,
                                     controls, values)
    assert_close(got, want, dtype, f"paulis={paulis} t={targets} theta={theta}")


@pytest.mark.parametrize("pauli", [Pauli.I, Pauli.X, Pauli.Y, Pauli.Z])
def test_theta_sign_is_positive(real, pauli):
    """exp(+i theta P), NOT exp(-i theta P)."""
    rng = rng_for("theta-sign", pauli)
    n, dtype, theta = 8, np.complex128, 0.7
    sv0 = random_state(rng, n, dtype)
    p = dense_pauli([pauli], [2], n)
    eye = np.eye(1 << n, dtype=np.complex128)
    plus = (np.cos(theta) * eye + 1j * np.sin(theta) * p) @ sv0
    minus = (np.cos(theta) * eye - 1j * np.sin(theta) * p) @ sv0

    want = real.apply_pauli_rotation(sv0.copy(), n, theta, [pauli], [2])
    np.testing.assert_allclose(want, plus, atol=1e-12)
    if pauli != Pauli.I:
        assert not np.allclose(want, minus)
    got = ref.apply_pauli_rotation(sv0.copy(), n, theta, [pauli], [2])
    np.testing.assert_allclose(got, plus, atol=1e-12)


def test_standard_rotation_gate_convention(real):
    """Callers get RZ(angle) = exp(-i*angle/2*Z) by passing theta = -angle/2."""
    rng = rng_for("rz-convention")
    n, dtype, angle = 8, np.complex128, 0.9
    sv0 = random_state(rng, n, dtype)
    rz = np.array([[np.exp(-1j * angle / 2), 0], [0, np.exp(1j * angle / 2)]],
                  dtype=np.complex128)
    via_matrix = ref.apply_matrix(sv0.copy(), n, rz, MatrixLayout.ROW, 0, [3],
                                  (), None, default_compute_type(dtype))
    via_rotation = real.apply_pauli_rotation(sv0.copy(), n, -angle / 2,
                                             [Pauli.Z], [3])
    np.testing.assert_allclose(via_matrix, via_rotation, atol=1e-12)


@pytest.mark.parametrize("dtype", DTYPES)
def test_pauli_identity_entries(real, dtype):
    """Pauli.I entries in the string act trivially; an all-I string is a global phase."""
    rng = rng_for("pauli-identity", dtype)
    n, theta = 10, 0.31
    sv0 = random_state(rng, n, dtype)
    for paulis, targets in (([Pauli.I], [4]),
                            ([Pauli.I, Pauli.X], [1, 6]),
                            ([Pauli.I, Pauli.I], [0, 2])):
        got = ref.apply_pauli_rotation(sv0.copy(), n, theta, paulis, targets)
        want = real.apply_pauli_rotation(sv0.copy(), n, theta, paulis, targets)
        assert_close(got, want, dtype, f"{paulis}@{targets}")


@pytest.mark.parametrize("dtype", DTYPES)
def test_pauli_rotation_equals_dense_matrix(real, dtype):
    """exp(i theta P) via apply_matrix on the full target set must agree."""
    rng = rng_for("pauli-dense", dtype)
    n, n_targets, theta = 12, 3, -1.1
    sv0 = random_state(rng, n, dtype)
    paulis = [Pauli.X, Pauli.Y, Pauli.Z]
    targets, controls, values = random_targets_controls(rng, n, n_targets, 1)
    # Build the 2^3 x 2^3 gate in the target sub-index basis (targets[0] = LSB).
    sub = np.array([[1]], dtype=np.complex128)
    for p in reversed(paulis):
        sub = np.kron(sub, _P[p])
    gate = (np.cos(theta) * np.eye(8, dtype=np.complex128)
            + 1j * np.sin(theta) * sub)
    a = ref.apply_pauli_rotation(sv0.copy(), n, theta, paulis, targets,
                                 controls, values)
    b = real.apply_matrix(sv0.copy(), n, gate.astype(np.complex128),
                          MatrixLayout.ROW, 0, targets, controls, values,
                          default_compute_type(dtype))
    assert_close(a, b, dtype)
