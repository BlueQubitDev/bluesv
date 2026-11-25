"""Differential tests: initialize_state_vector vs real cuStateVec."""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import StateVectorType

from .conftest import DTYPES, assert_close


@pytest.mark.parametrize("sv_type", list(StateVectorType))
@pytest.mark.parametrize("n_index_bits", [1, 2, 3, 8, 12])
@pytest.mark.parametrize("dtype", DTYPES)
def test_initialize_state_vector(real, sv_type, n_index_bits, dtype):
    sv_ref = np.full(1 << n_index_bits, 7.0 + 3.0j, dtype=dtype)
    sv_real = sv_ref.copy()
    ref.initialize_state_vector(sv_ref, n_index_bits, sv_type)
    real.initialize_state_vector(sv_real, n_index_bits, sv_type)
    assert_close(sv_ref, sv_real, dtype, f"{sv_type.name} n={n_index_bits}")
    np.testing.assert_allclose(np.linalg.norm(sv_ref), 1.0, rtol=1e-6, atol=1e-6)


def test_ghz_and_w_shapes(real):
    n, dtype = 4, np.complex128
    sv = np.zeros(1 << n, dtype=dtype)
    real.initialize_state_vector(sv, n, StateVectorType.GHZ)
    nz = np.flatnonzero(np.abs(sv) > 0)
    np.testing.assert_array_equal(nz, [0, (1 << n) - 1])
    sv = np.zeros(1 << n, dtype=dtype)
    real.initialize_state_vector(sv, n, StateVectorType.W)
    nz = np.flatnonzero(np.abs(sv) > 0)
    np.testing.assert_array_equal(nz, [1 << q for q in range(n)])
