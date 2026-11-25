"""Reference semantics for index-bit permutation (``custatevecSwapIndexBits``).

Verified conventions (see ``src/bluesv/tests/test_swap_index_bits.py``):

* ``new[i] = old[sigma(i)]`` where sigma is the *simultaneous* product of the
  given bit transpositions.  Pairs must be disjoint -- the real library
  rejects a degenerate pair ``(a, a)`` and a bit repeated across pairs with
  ``INVALID_VALUE``, so "simultaneous vs sequential" never arises.
* The mask constrains the **source** index: element ``i`` is rewritten iff
  ``sigma(i)`` matches ``mask_bit_string``/``mask_ordering`` (same per-bit
  convention as ``abs2sum_array``); non-matching destinations are left
  untouched.  The masked case is therefore a *copy*, not a permutation -- an
  amplitude can end up duplicated.  A probe with the mask on a swapped bit
  distinguishes source- from destination-mask, and only the source-mask
  model matches the real library bit-exactly.
"""

from __future__ import annotations

import numpy as np

from .indexing import check_bits

__all__ = [
    "swap_index_bits",
    "multi_device_swap_index_bits",
    "check_swapped_bits",
    "check_multi_device_swapped_bits",
    "swap_mask_and_value",
]


def check_swapped_bits(swapped_bits, n_index_bits):
    """Validate a list of index-bit transpositions -> list of ``(a, b)`` pairs.

    A degenerate pair ``(a, a)``, a bit repeated across pairs, or a bit out of
    range all raise ``ValueError`` (the real library's ``INVALID_VALUE``).
    """
    pairs = [(int(a), int(b)) for a, b in swapped_bits]
    check_bits([b for p in pairs for b in p], n_index_bits, "swapped_bits")
    return pairs


def swap_mask_and_value(mask_bit_string, mask_ordering, n_index_bits):
    """Return ``(mask, value)`` so a source index matches iff ``i & mask == value``."""
    mask_ordering = check_bits(mask_ordering, n_index_bits, "mask_ordering")
    mask_bit_string = [int(b) for b in (mask_bit_string or ())]
    if len(mask_bit_string) != len(mask_ordering):
        raise ValueError("mask_bit_string and mask_ordering must have equal length")
    if any(v not in (0, 1) for v in mask_bit_string):
        raise ValueError("mask_bit_string entries must be 0 or 1")
    mask = value = 0
    for v, b in zip(mask_bit_string, mask_ordering):
        mask |= 1 << b
        value |= v << b
    return mask, value


def swap_index_bits(
    sv,
    n_index_bits,
    swapped_bits=(),
    mask_bit_string=(),
    mask_ordering=(),
):
    """``custatevecSwapIndexBits``: reorder amplitudes in place.

    ``new[i] = old[sigma(i)]`` for every index whose *source* ``sigma(i)``
    matches the mask; every other element is untouched.
    """
    sv = np.asarray(sv)
    pairs = check_swapped_bits(swapped_bits, n_index_bits)
    mask, value = swap_mask_and_value(mask_bit_string, mask_ordering,
                                      n_index_bits)
    idx = np.arange(1 << n_index_bits, dtype=np.int64)
    sig = idx.copy()
    for a, b in pairs:
        d = ((idx >> np.int64(a)) ^ (idx >> np.int64(b))) & np.int64(1)
        sig ^= (d << np.int64(a)) | (d << np.int64(b))
    sel = (sig & np.int64(mask)) == np.int64(value)
    sv[sel] = sv[sig[sel]]
    return sv


def check_multi_device_swapped_bits(swapped_bits, n_global_index_bits,
                                    n_local_index_bits):
    """Validate ``multi_device_swap_index_bits`` transpositions -> pairs.

    Same rules as :func:`check_swapped_bits` over the full-SV bit range
    ``n_global + n_local``, plus the two MDSIB-specific rejections pinned
    against cuStateVec: ``n_global_index_bits == 0`` (the single-device case is
    ``swap_index_bits``, not degenerate MDSIB) and a local-only pair (every
    pair must involve a global index bit; local-local swaps belong to the
    per-device function).
    """
    n_global = int(n_global_index_bits)
    n_local = int(n_local_index_bits)
    if n_global < 1:
        raise ValueError(
            "multi_device_swap_index_bits requires n_global_index_bits >= 1 "
            "(use swap_index_bits for a single device)")
    pairs = check_swapped_bits(swapped_bits, n_global + n_local)
    for a, b in pairs:
        if a < n_local and b < n_local:
            raise ValueError(
                f"pair ({a}, {b}) touches no global index bit "
                f"(n_local_index_bits={n_local}); local-local swaps belong "
                f"to swap_index_bits")
    return pairs


def multi_device_swap_index_bits(
    sub_svs,
    n_global_index_bits,
    n_local_index_bits,
    swapped_bits=(),
    mask_bit_string=(),
    mask_ordering=(),
):
    """``custatevecMultiDeviceSwapIndexBits``: swap bits across sub-SVs in place.

    ``sub_svs`` is a sequence of ``2**n_global`` arrays; ``sub_svs[p]`` holds
    global indices ``p * 2**n_local .. (p+1) * 2**n_local - 1``, so global bit
    ``j`` is full-SV index bit ``n_local + j`` and ``swapped_bits`` / the mask
    use full-SV bit numbering (conventions pinned bit-exact against the real
    library by ``src/bluesv/tools/probe_multigpu.py``).  The model is simply
    :func:`swap_index_bits` on the concatenated state vector.
    """
    n_global = int(n_global_index_bits)
    n_local = int(n_local_index_bits)
    pairs = check_multi_device_swapped_bits(swapped_bits, n_global, n_local)
    if len(sub_svs) != 1 << n_global:
        raise ValueError(
            f"expected {1 << n_global} sub-state-vectors, got {len(sub_svs)}")
    full = np.concatenate([np.asarray(s).reshape(-1) for s in sub_svs])
    swap_index_bits(full, n_global + n_local, pairs, mask_bit_string,
                    mask_ordering)
    for p, s in enumerate(sub_svs):
        np.asarray(s).reshape(-1)[:] = full[p << n_local:(p + 1) << n_local]
    return sub_svs
