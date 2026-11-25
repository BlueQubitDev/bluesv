"""Host-side plumbing shared by the bluesv GPU API.

Two jobs:

* **Pointer marshalling** -- the public API mirrors the C signatures as
  wrapped in ``src/bluesv/tests/realsv.py``, so state vectors arrive as raw device
  pointers and matrices / outputs as raw *host* pointers.  The helpers below
  turn either of those (or a plain NumPy / CuPy array) into something usable.
* **Index planning** -- the ``pdep`` low-mask table, control value and target
  offset table that every grouped kernel takes as by-value structs.
"""

from __future__ import annotations

import ctypes

import numpy as np

import cupy as cp

from bluesv.ref.indexing import check_bits, control_mask_and_value, normalize_controls

__all__ = [
    "MASKS_DT", "OFFS_DT", "INTS_DT", "MAXF",
    "masks_struct", "offs_struct", "ints_struct",
    "device_sv", "host_array", "host_matrix",
    "IndexPlan", "plan_groups", "target_offsets",
    "grid_1d",
]

MAXF = 64

#: By-value kernel-argument buffers.  CuPy only accepts a **size-one** NumPy
#: array as a by-value parameter, and it marshals it by taking
#: ``__array_interface__['data']`` -- which for a *structured* dtype goes
#: through ``numpy.core._internal._array_descr``, a pure-Python walk of the
#: field list costing ~2.5 us **per argument per launch**.  An opaque
#: ``np.void`` dtype of the right size has the same layout (the CUDA driver
#: copies ``sizeof(struct)`` bytes from the pointer and never looks at the
#: NumPy description) but a C-level ``descr``, so a launch with two of these
#: costs 5.9 us instead of 8.4 us.  The payload is written through an
#: int64/int32 view before the ``view(...)`` collapse below.
MASKS_DT = np.dtype((np.void, MAXF * 8))
OFFS_DT = np.dtype((np.void, MAXF * 8))
INTS_DT = np.dtype((np.void, MAXF * 4))

_CTYPE = {
    np.dtype(np.float64): ctypes.c_double,
    np.dtype(np.float32): ctypes.c_float,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.int32): ctypes.c_int32,
}


# ------------------------------------------------------------ by-value structs

def masks_struct(values):
    """A ``Masks`` kernel argument (CuPy passes a size-one NumPy array by value)."""
    if len(values) > MAXF:
        raise ValueError(f"at most {MAXF} fixed index bits are supported")
    v = np.zeros(MAXF, dtype=np.int64)
    v[: len(values)] = values
    return v.view(MASKS_DT)


def offs_struct(values):
    if len(values) > MAXF:
        raise ValueError(f"by-value offset table holds at most {MAXF} entries")
    v = np.zeros(MAXF, dtype=np.int64)
    v[: len(values)] = values
    return v.view(OFFS_DT)


def ints_struct(values):
    if len(values) > MAXF:
        raise ValueError(f"by-value int table holds at most {MAXF} entries")
    v = np.zeros(MAXF, dtype=np.int32)
    v[: len(values)] = values
    return v.view(INTS_DT)


# ------------------------------------------------------------ pointer marshal

#: Memoized raw-pointer state-vector views.  Building the
#: ``UnownedMemory`` / ``MemoryPointer`` / ``ndarray`` chain costs ~8 us, and a
#: caller that drives us in a loop (the benchmark suite, ``bluesv.cirqsim``)
#: passes the same pointer every time.  The view owns nothing, so a stale entry
#: can only be handed back for a pointer+size+dtype the caller is re-using,
#: which is exactly when it is still the right view.
_SV_VIEWS = {}
_SV_VIEWS_MAX = 64


def device_sv(sv, n_index_bits, dtype):
    """Wrap a state vector (device pointer or CuPy array) as a CuPy array."""
    dtype = np.dtype(dtype)
    n = 1 << int(n_index_bits)
    if isinstance(sv, cp.ndarray):
        if sv.size != n:
            raise ValueError("state vector size does not match n_index_bits")
        if sv.dtype != dtype:
            raise TypeError(f"state vector dtype {sv.dtype} != {dtype}")
        return sv.reshape(-1)
    ptr = int(sv)
    key = (ptr, n, dtype.char)
    view = _SV_VIEWS.get(key)
    if view is not None:
        return view
    nbytes = n * dtype.itemsize
    mem = cp.cuda.UnownedMemory(ptr, nbytes, None)
    view = cp.ndarray((n,), dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))
    if len(_SV_VIEWS) >= _SV_VIEWS_MAX:
        _SV_VIEWS.clear()
    _SV_VIEWS[key] = view
    return view


def host_array(ptr, count, dtype):
    """A writable NumPy view of ``count`` ``dtype`` elements of host memory."""
    dtype = np.dtype(dtype)
    if isinstance(ptr, np.ndarray):
        return ptr.reshape(-1)[:count]
    if np.issubdtype(dtype, np.complexfloating):
        base = np.dtype(np.float64 if dtype.itemsize == 16 else np.float32)
        buf = (_CTYPE[base] * (2 * count)).from_address(int(ptr))
        return np.ctypeslib.as_array(buf).view(dtype)
    buf = (_CTYPE[dtype] * count).from_address(int(ptr))
    return np.ctypeslib.as_array(buf)


def host_matrix(matrix, count, dtype):
    """Read a matrix argument (host pointer / NumPy / CuPy) as a flat NumPy array."""
    if isinstance(matrix, cp.ndarray):
        return cp.asnumpy(matrix).reshape(-1)
    if isinstance(matrix, np.ndarray):
        return matrix
    if isinstance(matrix, (list, tuple)):
        return np.asarray(matrix)
    return host_array(matrix, count, dtype).copy()


# ------------------------------------------------------------- index planning

class IndexPlan:
    """The ``pdep`` expansion of a group id into a state-vector index.

    ``lomask`` holds ``(1 << p) - 1`` for each fixed index bit ``p`` in
    ascending order; the kernel inserts a zero bit at each position in turn
    and finally OR's in ``base_value`` (the required control-bit values).
    """

    __slots__ = ("lomask", "n_fixed", "base_value", "n_groups", "masks")

    def __init__(self, n_index_bits, fixed_bits, base_value=0):
        fixed = sorted(int(b) for b in fixed_bits)
        self.lomask = [(1 << b) - 1 for b in fixed]
        self.n_fixed = len(fixed)
        self.base_value = int(base_value)
        self.n_groups = 1 << (int(n_index_bits) - self.n_fixed)
        self.masks = masks_struct(self.lomask)

    def args(self):
        return (self.masks, np.int32(self.n_fixed), np.int64(self.base_value))


def plan_groups(n_index_bits, targets, controls=(), control_bit_values=None,
                what="targets"):
    """Validate targets/controls and build the group :class:`IndexPlan`."""
    targets = check_bits(targets, n_index_bits, what)
    controls, values = normalize_controls(controls, control_bit_values)
    check_bits(controls, n_index_bits, "controls")
    if set(targets) & set(controls):
        raise ValueError("targets and controls must be disjoint")
    _, ctrl_value = control_mask_and_value(controls, values)
    return targets, controls, IndexPlan(n_index_bits, targets + controls, ctrl_value)


def target_offsets(targets):
    """``off[s] = sum_j ((s >> j) & 1) << targets[j]`` (targets[0] is the LSB)."""
    k = len(targets)
    off = np.zeros(1 << k, dtype=np.int64)
    for s in range(1 << k):
        v = 0
        for j in range(k):
            if (s >> j) & 1:
                v |= 1 << targets[j]
        off[s] = v
    return off


def grid_1d(n, threads=256, max_blocks=65535):
    """Grid-stride launch config for an ``n``-element elementwise kernel."""
    blocks = (int(n) + threads - 1) // threads
    return max(1, min(blocks, max_blocks)), threads
