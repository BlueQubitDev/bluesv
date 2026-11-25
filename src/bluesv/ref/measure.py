"""Reference semantics for abs2sum / collapse / measure.

Verified conventions (see ``src/bluesv/tests/test_measure.py``):

* ``abs2sum_array``: output index bit ``j`` is state-vector index bit
  ``bit_ordering[j]`` (little-endian, ``bit_ordering[0]`` = LSB of the output
  index).  ``mask_bit_string[j]`` constrains index bit ``mask_ordering[j]``.
* ``collapse_*``: the caller supplies ``norm`` = the *squared* norm of the
  surviving subspace; the library zeroes the non-selected amplitudes and
  scales the survivors by ``1/sqrt(norm)``.  A wrong ``norm`` yields an
  un-normalized state -- the library does not recompute it.
* ``measure_on_z_basis``: parity 0 iff ``randnum < abs2sum0/(abs2sum0+abs2sum1)``.
* ``batch_measure``: the marginal distribution over the measured bits is
  enumerated in **ascending state-vector bit position** order, *not* in
  ``bit_ordering`` order (``bit_ordering`` only says where each measured bit
  lands in the output array).  Equivalent to measuring the bits sequentially
  from the lowest index bit up.  The distribution is normalized by the total
  squared norm, and collapse renormalizes the survivors to unit norm.
"""

from __future__ import annotations

import numpy as np

from .enums import CollapseOp
from .indexing import check_bits, deposit_bits, extract_bits

__all__ = [
    "abs2sum_on_z_basis",
    "abs2sum_array",
    "collapse_on_z_basis",
    "collapse_by_bit_string",
    "measure_on_z_basis",
    "batch_measure",
]


def _idx(n_index_bits):
    return np.arange(1 << n_index_bits, dtype=np.int64)


def _parity(n_index_bits, basis_bits):
    par = np.zeros(1 << n_index_bits, dtype=np.int64)
    idx = _idx(n_index_bits)
    for b in basis_bits:
        par ^= (idx >> np.int64(b)) & np.int64(1)
    return par


def abs2sum_on_z_basis(sv, n_index_bits, get_parity0, get_parity1, basis_bits):
    """``custatevecAbs2SumOnZBasis`` -> ``(abs2sum0, abs2sum1)``.

    Returns ``None`` in a slot whose ``get_parityN`` flag is false, matching
    the cuquantum Python binding.
    """
    sv = np.asarray(sv)
    basis_bits = check_bits(basis_bits, n_index_bits, "basis_bits")
    p = np.abs(sv.astype(np.complex128, copy=False)) ** 2
    par = _parity(n_index_bits, basis_bits)
    s0 = float(p[par == 0].sum()) if get_parity0 else None
    s1 = float(p[par == 1].sum()) if get_parity1 else None
    return s0, s1


def abs2sum_array(
    sv,
    n_index_bits,
    bit_ordering=(),
    mask_bit_string=(),
    mask_ordering=(),
):
    """``custatevecAbs2SumArray`` -> float64 array of length ``2**len(bit_ordering)``."""
    sv = np.asarray(sv)
    bit_ordering = check_bits(bit_ordering, n_index_bits, "bit_ordering")
    mask_ordering = check_bits(mask_ordering, n_index_bits, "mask_ordering")
    mask_bit_string = [int(b) for b in (mask_bit_string or ())]
    if len(mask_bit_string) != len(mask_ordering):
        raise ValueError("mask_bit_string and mask_ordering must have equal length")
    if set(bit_ordering) & set(mask_ordering):
        raise ValueError("bit_ordering and mask_ordering must be disjoint")

    p = np.abs(sv.astype(np.complex128, copy=False)) ** 2
    idx = _idx(n_index_bits)
    if mask_ordering:
        want = int(deposit_bits(np.int64(sum(v << j for j, v in enumerate(mask_bit_string))),
                                mask_ordering))
        mask = 0
        for b in mask_ordering:
            mask |= 1 << b
        keep = (idx & np.int64(mask)) == np.int64(want)
    else:
        keep = np.ones(idx.size, dtype=bool)

    out = np.zeros(1 << len(bit_ordering), dtype=np.float64)
    if len(bit_ordering):
        bins = extract_bits(idx[keep], bit_ordering)
        np.add.at(out, bins, p[keep])
    else:
        out[0] = p[keep].sum()
    return out


def collapse_on_z_basis(sv, n_index_bits, parity, basis_bits, norm):
    """``custatevecCollapseOnZBasis``: zero the other parity, scale by ``1/sqrt(norm)``."""
    sv = np.asarray(sv)
    basis_bits = check_bits(basis_bits, n_index_bits, "basis_bits")
    if int(parity) not in (0, 1):
        raise ValueError("parity must be 0 or 1")
    par = _parity(n_index_bits, basis_bits)
    keep = par == int(parity)
    sv[~keep] = 0
    sv[keep] = (sv[keep].astype(np.complex128, copy=False)
                / np.sqrt(float(norm))).astype(sv.dtype, copy=False)
    return sv


def _bit_string_selector(n_index_bits, bit_string, bit_ordering):
    bit_ordering = check_bits(bit_ordering, n_index_bits, "bit_ordering")
    bit_string = [int(b) for b in bit_string]
    if len(bit_string) != len(bit_ordering):
        raise ValueError("bit_string and bit_ordering must have equal length")
    if any(b not in (0, 1) for b in bit_string):
        raise ValueError("bit_string entries must be 0 or 1")
    idx = _idx(n_index_bits)
    keep = np.ones(idx.size, dtype=bool)
    for b, pos in zip(bit_string, bit_ordering):
        keep &= (((idx >> np.int64(pos)) & np.int64(1)) == np.int64(b))
    return keep


def collapse_by_bit_string(sv, n_index_bits, bit_string, bit_ordering, norm):
    """``custatevecCollapseByBitString``: project onto the bit string, scale by ``1/sqrt(norm)``."""
    sv = np.asarray(sv)
    keep = _bit_string_selector(n_index_bits, bit_string, bit_ordering)
    sv[~keep] = 0
    sv[keep] = (sv[keep].astype(np.complex128, copy=False)
                / np.sqrt(float(norm))).astype(sv.dtype, copy=False)
    return sv


def measure_on_z_basis(
    sv, n_index_bits, basis_bits, randnum, collapse=CollapseOp.NONE
):
    """``custatevecMeasureOnZBasis`` -> parity (0/1), optionally collapsing in place."""
    if not 0.0 <= float(randnum) < 1.0:
        raise ValueError("randnum must be in [0, 1)")
    s0, s1 = abs2sum_on_z_basis(sv, n_index_bits, True, True, basis_bits)
    total = s0 + s1
    parity = 0 if float(randnum) < s0 / total else 1
    if CollapseOp(collapse) == CollapseOp.NORMALIZE_AND_ZERO:
        collapse_on_z_basis(sv, n_index_bits, parity, basis_bits, s0 if parity == 0 else s1)
    return parity


def batch_measure(
    sv, n_index_bits, bit_ordering, randnum, collapse=CollapseOp.NONE
):
    """``custatevecBatchMeasure`` -> list of measured bits, one per ``bit_ordering`` entry.

    ``result[j]`` is the outcome of index bit ``bit_ordering[j]``.
    """
    if not 0.0 <= float(randnum) < 1.0:
        raise ValueError("randnum must be in [0, 1)")
    sv = np.asarray(sv)
    bit_ordering = check_bits(bit_ordering, n_index_bits, "bit_ordering")
    # The cumulative marginal is enumerated over the measured bits taken in
    # ascending index-bit-position order (a `pext` of the linear index).
    sorted_bits = sorted(bit_ordering)
    length = len(sorted_bits)
    p = np.abs(sv.astype(np.complex128, copy=False)) ** 2
    bins = extract_bits(_idx(n_index_bits), sorted_bits)
    marginal = np.zeros(1 << length, dtype=np.float64)
    np.add.at(marginal, bins, p)
    total = marginal.sum()
    cumulative = np.cumsum(marginal) / total
    k = int(np.searchsorted(cumulative, float(randnum), side="right"))
    k = min(k, (1 << length) - 1)

    value = {b: (k >> j) & 1 for j, b in enumerate(sorted_bits)}
    bit_string = [value[b] for b in bit_ordering]

    if CollapseOp(collapse) == CollapseOp.NORMALIZE_AND_ZERO:
        keep = _bit_string_selector(n_index_bits, bit_string, bit_ordering)
        norm = float((np.abs(sv[keep].astype(np.complex128, copy=False)) ** 2).sum())
        collapse_by_bit_string(sv, n_index_bits, bit_string, bit_ordering, norm)
    return bit_string
