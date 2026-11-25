"""Differential tests: abs2sum / collapse / measure vs real cuStateVec."""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import CollapseOp

from .conftest import DTYPES, TOL, assert_close, random_state, rng_for

# abs2sum results are real fp64 accumulations; the GPU reduction order differs
# from NumPy's, so use precision-appropriate tolerances on the sums themselves.
ABS2SUM_TOL = {
    np.dtype(np.complex64): dict(rtol=1e-6, atol=1e-7),
    np.dtype(np.complex128): dict(rtol=1e-12, atol=1e-14),
}


def _bits(rng, n, k):
    return [int(b) for b in rng.permutation(n)[:k]]


@pytest.mark.parametrize("n_basis_bits", [1, 2, 3, 5])
@pytest.mark.parametrize("dtype", DTYPES)
def test_abs2sum_on_z_basis(real, n_basis_bits, dtype):
    rng = rng_for("abs2sum-z", n_basis_bits, dtype)
    n = int(rng.choice([10, 12, 14]))
    sv = random_state(rng, n, dtype)
    basis = _bits(rng, n, n_basis_bits)
    for flags in ((True, True), (True, False), (False, True)):
        got = ref.abs2sum_on_z_basis(sv, n, flags[0], flags[1], basis)
        want = real.abs2sum_on_z_basis(sv, n, flags[0], flags[1], basis)
        assert (got[0] is None) == (want[0] is None)
        assert (got[1] is None) == (want[1] is None)
        for g, w in zip(got, want):
            if g is not None:
                np.testing.assert_allclose(g, w, **ABS2SUM_TOL[np.dtype(dtype)])


@pytest.mark.parametrize("bit_ordering_len", [1, 2, 3, 4])
@pytest.mark.parametrize("mask_len", [0, 1, 2, 3])
@pytest.mark.parametrize("dtype", DTYPES)
def test_abs2sum_array(real, bit_ordering_len, mask_len, dtype):
    rng = rng_for("abs2sum-array", bit_ordering_len, mask_len, dtype)
    n = int(rng.choice([10, 12, 14]))
    sv = random_state(rng, n, dtype)
    bits = _bits(rng, n, bit_ordering_len + mask_len)
    bit_ordering = bits[:bit_ordering_len]
    mask_ordering = bits[bit_ordering_len:]
    mask_bit_string = [int(v) for v in rng.integers(0, 2, size=mask_len)]
    got = ref.abs2sum_array(sv, n, bit_ordering, mask_bit_string, mask_ordering)
    want = real.abs2sum_array(sv, n, bit_ordering, mask_bit_string, mask_ordering)
    np.testing.assert_allclose(got, want, **ABS2SUM_TOL[np.dtype(dtype)])


@pytest.mark.parametrize("dtype", DTYPES)
def test_abs2sum_array_bit_ordering_is_little_endian(real, dtype):
    """Output index bit j == state-vector index bit bit_ordering[j]."""
    rng = rng_for("abs2sum-order", dtype)
    n = 10
    sv = random_state(rng, n, dtype)
    a = real.abs2sum_array(sv, n, [4, 1])
    b = real.abs2sum_array(sv, n, [1, 4])
    # bins 1 and 2 swap when the ordering is reversed
    np.testing.assert_allclose(a[[0, 1, 2, 3]], b[[0, 2, 1, 3]], rtol=1e-6, atol=1e-7)
    np.testing.assert_allclose(ref.abs2sum_array(sv, n, [4, 1]), a,
                               **ABS2SUM_TOL[np.dtype(dtype)])


@pytest.mark.parametrize("n_basis_bits", [1, 2, 3])
@pytest.mark.parametrize("parity", [0, 1])
@pytest.mark.parametrize("dtype", DTYPES)
def test_collapse_on_z_basis(real, n_basis_bits, parity, dtype):
    rng = rng_for("collapse-z", n_basis_bits, parity, dtype)
    n = 12
    sv0 = random_state(rng, n, dtype)
    basis = _bits(rng, n, n_basis_bits)
    norm = ref.abs2sum_on_z_basis(sv0, n, True, True, basis)[parity]
    got = ref.collapse_on_z_basis(sv0.copy(), n, parity, basis, norm)
    want = real.collapse_on_z_basis(sv0.copy(), n, parity, basis, norm)
    assert_close(got, want, dtype)
    np.testing.assert_allclose(np.linalg.norm(got), 1.0,
                               **TOL[np.dtype(dtype)])


@pytest.mark.parametrize("dtype", DTYPES)
def test_collapse_caller_supplied_norm_is_used_verbatim(real, dtype):
    """The library does NOT recompute the norm -- a wrong norm gives an unnormalized SV."""
    rng = rng_for("collapse-norm", dtype)
    n = 10
    sv0 = random_state(rng, n, dtype)
    basis = [0, 3]
    true_norm = ref.abs2sum_on_z_basis(sv0, n, True, True, basis)[0]
    bogus = true_norm * 4.0
    got = ref.collapse_on_z_basis(sv0.copy(), n, 0, basis, bogus)
    want = real.collapse_on_z_basis(sv0.copy(), n, 0, basis, bogus)
    assert_close(got, want, dtype)
    np.testing.assert_allclose(np.linalg.norm(got), 0.5, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("bit_string_len", [1, 2, 3, 4])
@pytest.mark.parametrize("dtype", DTYPES)
def test_collapse_by_bit_string(real, bit_string_len, dtype):
    rng = rng_for("collapse-bs", bit_string_len, dtype)
    n = 12
    sv0 = random_state(rng, n, dtype)
    bit_ordering = _bits(rng, n, bit_string_len)
    bit_string = [int(v) for v in rng.integers(0, 2, size=bit_string_len)]
    norm = float(ref.abs2sum_array(sv0, n, bit_ordering)[
        sum(b << j for j, b in enumerate(bit_string))])
    got = ref.collapse_by_bit_string(sv0.copy(), n, bit_string, bit_ordering, norm)
    want = real.collapse_by_bit_string(sv0.copy(), n, bit_string, bit_ordering, norm)
    assert_close(got, want, dtype)


@pytest.mark.parametrize("n_basis_bits", [1, 2, 3])
@pytest.mark.parametrize("collapse", [CollapseOp.NONE, CollapseOp.NORMALIZE_AND_ZERO])
@pytest.mark.parametrize("dtype", DTYPES)
def test_measure_on_z_basis(real, n_basis_bits, collapse, dtype):
    rng = rng_for("measure-z", n_basis_bits, collapse, dtype)
    n = 12
    sv0 = random_state(rng, n, dtype)
    basis = _bits(rng, n, n_basis_bits)
    for randnum in np.linspace(0.0, 0.999, 17):
        sv_ref, sv_real = sv0.copy(), sv0.copy()
        p_ref = ref.measure_on_z_basis(sv_ref, n, basis, float(randnum), collapse)
        p_real = real.measure_on_z_basis(sv_real, n, basis, float(randnum), collapse)
        assert p_ref == p_real, f"randnum={randnum}"
        assert_close(sv_ref, sv_real, dtype, f"randnum={randnum}")


@pytest.mark.parametrize("bit_string_len", [1, 2, 3, 5])
@pytest.mark.parametrize("collapse", [CollapseOp.NONE, CollapseOp.NORMALIZE_AND_ZERO])
@pytest.mark.parametrize("dtype", DTYPES)
def test_batch_measure(real, bit_string_len, collapse, dtype):
    rng = rng_for("batch-measure", bit_string_len, collapse, dtype)
    n = 12
    sv0 = random_state(rng, n, dtype)
    bit_ordering = _bits(rng, n, bit_string_len)
    for randnum in np.linspace(0.0, 0.999, 21):
        sv_ref, sv_real = sv0.copy(), sv0.copy()
        b_ref = ref.batch_measure(sv_ref, n, bit_ordering, float(randnum), collapse)
        b_real = real.batch_measure(sv_real, n, bit_ordering, float(randnum), collapse)
        assert b_ref == b_real, f"randnum={randnum} ordering={bit_ordering}"
        assert_close(sv_ref, sv_real, dtype, f"randnum={randnum}")


def test_batch_measure_marginal_uses_sorted_bit_positions(real):
    """bit_ordering only permutes the OUTPUT; the cumulative marginal is
    enumerated in ascending state-vector bit-position order."""
    rng = rng_for("batch-measure-order")
    n, dtype = 10, np.complex128
    sv0 = random_state(rng, n, dtype)
    order_a = [3, 0, 7]
    order_b = [7, 3, 0]
    for randnum in np.linspace(0.0, 0.999, 25):
        a = real.batch_measure(sv0.copy(), n, order_a, float(randnum), CollapseOp.NONE)
        b = real.batch_measure(sv0.copy(), n, order_b, float(randnum), CollapseOp.NONE)
        # same physical outcome, only the output slots are permuted
        assert {p: v for p, v in zip(order_a, a)} == {p: v for p, v in zip(order_b, b)}
        assert a == ref.batch_measure(sv0.copy(), n, order_a, float(randnum),
                                      CollapseOp.NONE)


@pytest.mark.parametrize("dtype", DTYPES)
def test_measure_on_unnormalized_state(real, dtype):
    """Measurement thresholds are normalized by the total squared norm."""
    rng = rng_for("measure-unnorm", dtype)
    n = 10
    sv0 = (random_state(rng, n, dtype) * 2.0).astype(dtype)
    for randnum in np.linspace(0.0, 0.999, 13):
        assert (ref.measure_on_z_basis(sv0.copy(), n, [1, 4], float(randnum),
                                       CollapseOp.NONE)
                == real.measure_on_z_basis(sv0.copy(), n, [1, 4], float(randnum),
                                           CollapseOp.NONE))
        assert (ref.batch_measure(sv0.copy(), n, [2, 5], float(randnum),
                                  CollapseOp.NONE)
                == real.batch_measure(sv0.copy(), n, [2, 5], float(randnum),
                                      CollapseOp.NONE))


@pytest.mark.parametrize("dtype", DTYPES)
def test_collapse_renormalizes_to_unit_norm_after_measure(real, dtype):
    """NORMALIZE_AND_ZERO renormalizes even when the input SV was unnormalized."""
    rng = rng_for("collapse-unnorm", dtype)
    n = 10
    sv0 = (random_state(rng, n, dtype) * 3.0).astype(dtype)
    sv = sv0.copy()
    ref.batch_measure(sv, n, [0, 2, 5], 0.5, CollapseOp.NORMALIZE_AND_ZERO)
    np.testing.assert_allclose(np.linalg.norm(sv), 1.0, rtol=1e-5, atol=1e-5)
    sv2 = sv0.copy()
    real.batch_measure(sv2, n, [0, 2, 5], 0.5, CollapseOp.NORMALIZE_AND_ZERO)
    assert_close(sv, sv2, dtype)
