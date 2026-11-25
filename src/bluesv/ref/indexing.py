"""Bit-index machinery shared by every reference op.

Conventions (all verified against real cuStateVec 1.6.0 -- see
``src/bluesv/tests/`` for the differential proofs):

* The state vector is little-endian: index bit ``b`` is qubit ``b``, bit 0 is
  the least significant bit of the linear amplitude index.
* For a k-target op, the 2^k sub-index used to address the matrix is
  ``sub = sum_j bit_{targets[j]}(i) << j`` -- i.e. ``targets[0]`` is the
  *least* significant bit of the matrix row/column index.
* ``control_bit_values[j]`` is the required value of index bit
  ``controls[j]``: 1 = ordinary control, 0 = anti-control.  When
  ``control_bit_values`` is omitted/empty all controls default to 1.
"""

from __future__ import annotations

import numpy as np

__all__ = [
    "deposit_bits",
    "extract_bits",
    "group_indices",
    "control_mask_and_value",
    "normalize_controls",
    "check_bits",
]


def deposit_bits(values, bit_positions):
    """Scatter the low bits of ``values`` onto ``bit_positions`` (a ``pdep``).

    ``out = sum_j ((values >> j) & 1) << bit_positions[j]``
    """
    values = np.asarray(values, dtype=np.int64)
    out = np.zeros_like(values)
    for j, b in enumerate(bit_positions):
        out |= ((values >> np.int64(j)) & np.int64(1)) << np.int64(b)
    return out


def extract_bits(values, bit_positions):
    """Gather ``bit_positions`` of ``values`` into consecutive low bits (a ``pext``).

    ``out = sum_j ((values >> bit_positions[j]) & 1) << j``
    """
    values = np.asarray(values, dtype=np.int64)
    out = np.zeros_like(values)
    for j, b in enumerate(bit_positions):
        out |= ((values >> np.int64(b)) & np.int64(1)) << np.int64(j)
    return out


def normalize_controls(controls, control_bit_values):
    """Return ``(controls, control_bit_values)`` as int lists, defaulting values to 1."""
    controls = [int(c) for c in (controls or ())]
    if control_bit_values is None or len(control_bit_values) == 0:
        values = [1] * len(controls)
    else:
        values = [int(v) for v in control_bit_values]
        if len(values) != len(controls):
            raise ValueError("control_bit_values length must match controls length")
        if any(v not in (0, 1) for v in values):
            raise ValueError("control bit values must be 0 or 1")
    return controls, values


def control_mask_and_value(controls, control_bit_values):
    """Return ``(mask, value)`` so that index ``i`` matches iff ``i & mask == value``."""
    controls, values = normalize_controls(controls, control_bit_values)
    mask = 0
    value = 0
    for c, v in zip(controls, values):
        mask |= 1 << c
        value |= v << c
    return mask, value


def check_bits(bits, n_index_bits, what="bits"):
    """Validate a list of distinct index-bit positions."""
    bits = [int(b) for b in bits]
    if any(b < 0 or b >= n_index_bits for b in bits):
        raise ValueError(f"{what} out of range for n_index_bits={n_index_bits}: {bits}")
    if len(set(bits)) != len(bits):
        raise ValueError(f"{what} must be distinct: {bits}")
    return bits


def group_indices(n_index_bits, targets, controls=(), control_bit_values=None):
    """Enumerate the amplitude groups touched by a controlled k-target op.

    Returns an ``int64`` array of shape ``(n_groups, 2**k)``.  Row ``g`` holds
    the 2^k linear amplitude indices of one group; column ``s`` is the
    amplitude whose target sub-index is ``s`` (``targets[0]`` = LSB of ``s``).
    Groups whose control bits do not match are omitted entirely.
    """
    targets = check_bits(targets, n_index_bits, "targets")
    controls, values = normalize_controls(controls, control_bit_values)
    check_bits(controls, n_index_bits, "controls")
    if set(targets) & set(controls):
        raise ValueError("targets and controls must be disjoint")

    k = len(targets)
    rest = [b for b in range(n_index_bits) if b not in targets]
    base = deposit_bits(np.arange(1 << len(rest), dtype=np.int64), rest)

    if controls:
        mask, value = control_mask_and_value(controls, values)
        base = base[(base & np.int64(mask)) == np.int64(value)]

    offsets = deposit_bits(np.arange(1 << k, dtype=np.int64), targets)
    return base[:, None] + offsets[None, :]
