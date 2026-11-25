"""Differential tests: the sampler quintet vs real cuStateVec."""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import SamplerOutput

from .conftest import DTYPES, random_state, rng_for


def _bits(rng, n, k):
    return [int(b) for b in rng.permutation(n)[:k]]


@pytest.mark.parametrize("bit_string_len", [1, 2, 3, 5, 8])
@pytest.mark.parametrize("output", [SamplerOutput.RANDNUM_ORDER,
                                    SamplerOutput.ASCENDING_ORDER])
@pytest.mark.parametrize("dtype", DTYPES)
def test_sampler_random(real, bit_string_len, output, dtype):
    rng = rng_for("sampler", bit_string_len, output, dtype)
    n = int(rng.choice([10, 12, 14]))
    sv = random_state(rng, n, dtype)
    bit_ordering = _bits(rng, n, bit_string_len)
    randnums = rng.uniform(0.0, 1.0, size=64)

    sampler = ref.Sampler(sv, n, n_max_shots=len(randnums)).preprocess()
    got = sampler.sample(bit_ordering, randnums, output)
    want = real.sample(sv, n, bit_ordering, randnums, output)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("dtype", DTYPES)
def test_sampler_bit_packing_is_little_endian(real, dtype):
    """Output bit j == state-vector index bit bit_ordering[j]."""
    rng = rng_for("sampler-pack", dtype)
    n = 12
    sv = random_state(rng, n, dtype)
    randnums = np.linspace(0.001, 0.999, 40)
    a = real.sample(sv, n, [7, 2, 5], randnums, SamplerOutput.RANDNUM_ORDER)
    b = real.sample(sv, n, [2, 5, 7], randnums, SamplerOutput.RANDNUM_ORDER)
    # relabel a's bits (7,2,5) into b's slots (2,5,7)
    relabelled = ((a >> 1) & 1) | (((a >> 2) & 1) << 1) | ((a & 1) << 2)
    np.testing.assert_array_equal(relabelled, b)
    sampler = ref.Sampler(sv, n).preprocess()
    np.testing.assert_array_equal(sampler.sample([7, 2, 5], randnums), a)


def test_sampler_ascending_order_sorts_bitstrings(real):
    """ASCENDING_ORDER sorts by bit-string VALUE, not by randnum."""
    rng = rng_for("sampler-ascending")
    n, dtype = 12, np.complex128
    sv = random_state(rng, n, dtype)
    bit_ordering = [1, 6, 3]
    randnums = np.array([0.9, 0.1, 0.55, 0.3, 0.77, 0.02, 0.44])
    rand_order = real.sample(sv, n, bit_ordering, randnums,
                             SamplerOutput.RANDNUM_ORDER)
    ascending = real.sample(sv, n, bit_ordering, randnums,
                            SamplerOutput.ASCENDING_ORDER)
    np.testing.assert_array_equal(ascending, np.sort(rand_order))
    sampler = ref.Sampler(sv, n).preprocess()
    np.testing.assert_array_equal(
        sampler.sample(bit_ordering, randnums, SamplerOutput.ASCENDING_ORDER),
        ascending)


@pytest.mark.parametrize("dtype", DTYPES)
def test_sampler_unnormalized_state(real, dtype):
    """The sampler normalizes internally; scaling the SV must not change results."""
    rng = rng_for("sampler-unnorm", dtype)
    n = 12
    sv = random_state(rng, n, dtype)
    scaled = (sv * 5.0).astype(dtype)
    randnums = rng.uniform(0.0, 1.0, size=48)
    a = real.sample(sv, n, [0, 3, 9], randnums)
    b = real.sample(scaled, n, [0, 3, 9], randnums)
    np.testing.assert_array_equal(a, b)
    sampler = ref.Sampler(scaled, n).preprocess()
    np.testing.assert_array_equal(sampler.sample([0, 3, 9], randnums), a)
    np.testing.assert_allclose(sampler.get_squared_norm(),
                               real.sampler_squared_norm(scaled, n),
                               rtol=1e-6)


def test_sampler_matches_abs2sum_marginals(real):
    """Property: sampler frequencies over a uniform randnum grid track abs2sum_array."""
    rng = rng_for("sampler-marginal")
    n, dtype = 12, np.complex128
    sv = random_state(rng, n, dtype)
    bit_ordering = [2, 7, 4]
    shots = 200000
    randnums = (np.arange(shots) + 0.5) / shots
    sampler = ref.Sampler(sv, n, n_max_shots=shots).preprocess()
    out = sampler.sample(bit_ordering, randnums)
    freq = np.bincount(out, minlength=8) / shots
    expected = ref.abs2sum_array(sv, n, bit_ordering)
    np.testing.assert_allclose(freq, expected, atol=2e-4)


def test_sampler_edge_randnums(real):
    """randnum == 0 and the largest representable randnum < 1 must agree."""
    rng = rng_for("sampler-edges")
    n, dtype = 10, np.complex128
    sv = random_state(rng, n, dtype)
    randnums = np.array([0.0, 1e-12, 0.5, 1.0 - 1e-12, np.nextafter(1.0, 0.0)])
    bit_ordering = [0, 1, 2, 3]
    sampler = ref.Sampler(sv, n).preprocess()
    np.testing.assert_array_equal(sampler.sample(bit_ordering, randnums),
                                  real.sample(sv, n, bit_ordering, randnums))
