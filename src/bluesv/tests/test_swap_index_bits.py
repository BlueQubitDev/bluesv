"""Differential tests: swap_index_bits vs real cuStateVec.

The op is a pure amplitude copy/permutation, so all three legs (ref, real
cuStateVec, bluesv.gpu) must agree **bit-exactly** -- the pinned validation
matrix is reproduced here.
"""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref

from .conftest import DTYPES, random_state, rng_for

#: pinned validation matrix sizes: C64 at n=10, C128 at n=12
N_FOR = {np.dtype(np.complex64): 10, np.dtype(np.complex128): 12}


def _check(real, sv, n, pairs, mask_bit_string=(), mask_ordering=()):
    got = ref.swap_index_bits(sv.copy(), n, pairs, mask_bit_string,
                              mask_ordering)
    want = real.swap_index_bits(sv.copy(), n, pairs, mask_bit_string,
                                mask_ordering)
    np.testing.assert_array_equal(got, want)
    return got


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_single_pair(real, dtype):
    rng = rng_for("swap-single", dtype)
    n = N_FOR[np.dtype(dtype)]
    sv = random_state(rng, n, dtype)
    _check(real, sv, n, [(0, n - 1)])


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_two_simultaneous_pairs(real, dtype):
    rng = rng_for("swap-two-pairs", dtype)
    n = N_FOR[np.dtype(dtype)]
    sv = random_state(rng, n, dtype)
    _check(real, sv, n, [(1, n - 2), (0, n - 1)])


@pytest.mark.parametrize("mask_len", [1, 2])
@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_masked(real, mask_len, dtype):
    """Mask disjoint from the swapped bits (source- and dest-mask coincide)."""
    rng = rng_for("swap-masked", mask_len, dtype)
    n = N_FOR[np.dtype(dtype)]
    sv = random_state(rng, n, dtype)
    mask_ordering = [3, 5][:mask_len]
    mask_bit_string = [1, 0][:mask_len]
    _check(real, sv, n, [(0, n - 1)], mask_bit_string, mask_ordering)


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_mask_on_swapped_bit(real, dtype):
    """The case that distinguishes source-mask from dest-mask semantics.

    With the mask on a swapped bit, only "element i is rewritten iff
    sigma(i) matches" reproduces the real library; the destination-mask
    model provably differs on this input (and the masked result is a copy,
    not a permutation -- amplitudes get duplicated).
    """
    rng = rng_for("swap-mask-overlap", dtype)
    n = N_FOR[np.dtype(dtype)]
    sv = random_state(rng, n, dtype)
    pairs = [(1, n - 2)]
    got = _check(real, sv, n, pairs, [1], [1])

    # destination-mask model: select on i instead of sigma(i)
    idx = np.arange(1 << n, dtype=np.int64)
    a, b = pairs[0]
    d = ((idx >> a) ^ (idx >> b)) & 1
    sig = idx ^ ((d << a) | (d << b))
    dest = sv.copy()
    sel = ((idx >> 1) & 1) == 1
    dest[sel] = sv[sig[sel]]
    assert not np.array_equal(got, dest), \
        "test input does not discriminate source- from dest-mask"


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_rejects_degenerate_pair(real, dtype):
    """(a, a) is INVALID_VALUE in the real library, ValueError in ref/gpu."""
    rng = rng_for("swap-degenerate", dtype)
    n = N_FOR[np.dtype(dtype)]
    sv = random_state(rng, n, dtype)
    with pytest.raises(Exception):
        real.swap_index_bits(sv.copy(), n, [(2, 2)])
    with pytest.raises(ValueError):
        ref.swap_index_bits(sv.copy(), n, [(2, 2)])


@pytest.mark.parametrize("dtype", DTYPES)
def test_swap_rejects_repeated_bit_across_pairs(real, dtype):
    """A bit repeated across pairs is INVALID_VALUE: pairs must be disjoint,
    so "simultaneous vs sequential" never arises."""
    rng = rng_for("swap-repeated", dtype)
    n = N_FOR[np.dtype(dtype)]
    sv = random_state(rng, n, dtype)
    with pytest.raises(Exception):
        real.swap_index_bits(sv.copy(), n, [(0, 1), (1, 2)])
    with pytest.raises(ValueError):
        ref.swap_index_bits(sv.copy(), n, [(0, 1), (1, 2)])
