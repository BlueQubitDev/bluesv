"""bluesv GPU handle: stream binding + workspace management.

Mirrors ``custatevecHandle_t``: :func:`create` returns an opaque integer, the
handle owns a default workspace (18 MiB on this box, matching real cuStateVec
1.6.0), and ``set_workspace`` lets the caller supply their own buffer.

The workspace doubles as a bump allocator for the small per-call device
buffers our kernels need (normalized gate matrix, target-offset tables,
reduction partials).  This keeps the per-launch cost off the CUDA allocator,
which matters because total simulation time is dominated by the number of
kernel launches (plan section 1.5).
"""

from __future__ import annotations

import contextlib
import itertools

import numpy as np

import cupy as cp

__all__ = [
    "DEFAULT_WORKSPACE_SIZE",
    "VERSION",
    "create",
    "destroy",
    "get_version",
    "get_default_workspace_size",
    "set_workspace",
    "set_stream",
    "get_handle",
]

#: ``custatevecGetVersion()`` of the API revision we clone (cuQuantum 24.08).
VERSION = 1600

#: Default workspace of the real library on an A100 80GB (see README.md).
DEFAULT_WORKSPACE_SIZE = 18874368

_ALIGN = 512


#: Gate matrices at or below this size are cached on the handle, keyed by
#: content (k <= 6 in either precision).  Bigger ones only arise from
#: caller-side gate fusion, where hashing the bytes would cost more than the
#: upload it saves.
MATRIX_CACHE_MAX_BYTES = 64 * 1024
#: Distinct matrices kept.  A circuit has a handful (H, T, CZ, ...); the cap
#: bounds the cache at 32 MiB and is a plain "full -> clear", since the
#: workload that overflows it has no reuse to preserve anyway.
MATRIX_CACHE_MAX_ENTRIES = 512


class _Handle:
    def __init__(self):
        self._stream = None
        self._buf = cp.empty(DEFAULT_WORKSPACE_SIZE, dtype=cp.uint8)
        self._ptr = int(self._buf.data.ptr)
        self._size = DEFAULT_WORKSPACE_SIZE
        self._offset = 0
        self._overflow = []      # keeps fallback allocations alive for the call
        self._matrices = {}      # content -> device copy, outlives the call

    # ------------------------------------------------------------ workspace
    def set_workspace(self, ptr, size):
        if ptr in (0, None):
            self._buf = cp.empty(DEFAULT_WORKSPACE_SIZE, dtype=cp.uint8)
            self._ptr = int(self._buf.data.ptr)
            self._size = DEFAULT_WORKSPACE_SIZE
        else:
            self._buf = None
            self._ptr = int(ptr)
            self._size = int(size)
        self._offset = 0

    @property
    def default_workspace_size(self):
        return DEFAULT_WORKSPACE_SIZE

    def scratch(self, count, dtype):
        """A device array of ``count`` ``dtype`` elements from the workspace.

        Falls back to a regular CuPy allocation if the workspace is exhausted,
        so a small workspace degrades performance but never correctness.
        """
        dtype = np.dtype(dtype)
        nbytes = int(count) * dtype.itemsize
        start = (self._offset + _ALIGN - 1) // _ALIGN * _ALIGN
        if nbytes == 0:
            return cp.empty(0, dtype=dtype)
        if start + nbytes <= self._size:
            self._offset = start + nbytes
            mem = cp.cuda.UnownedMemory(self._ptr + start, nbytes, self)
            return cp.ndarray((int(count),), dtype=dtype,
                              memptr=cp.cuda.MemoryPointer(mem, 0))
        arr = cp.empty(int(count), dtype=dtype)
        self._overflow.append(arr)
        return arr

    def upload(self, host_array):
        """Copy a small host array into workspace scratch."""
        host_array = np.ascontiguousarray(host_array)
        dev = self.scratch(host_array.size, host_array.dtype)
        dev.set(host_array.reshape(-1))
        return dev

    def cached_upload(self, key, host_array):
        """``upload`` with a content-keyed device copy that outlives the call.

        ``host_array.set()`` is a *synchronous* H2D ``cudaMemcpy`` and was the
        single biggest item of per-call host time (~10 us of ~86).  A caller
        replaying a circuit applies the same handful of gate matrices over and
        over, so keeping the device copies alive removes the copy entirely.
        The buffers are **not** bump-allocated -- they have to survive the next
        ``use()`` reset -- and are freed with the handle.
        """
        dev = self._matrices.get(key)
        if dev is not None:
            return dev
        if len(self._matrices) >= MATRIX_CACHE_MAX_ENTRIES:
            self._matrices.clear()
        dev = cp.empty(host_array.size, dtype=host_array.dtype)
        dev.set(host_array.reshape(-1))
        self._matrices[key] = dev
        return dev

    # --------------------------------------------------------------- stream
    def set_stream(self, stream_ptr):
        if stream_ptr in (0, None):
            self._stream = None
        elif isinstance(stream_ptr, cp.cuda.Stream):
            self._stream = stream_ptr
        else:
            self._stream = cp.cuda.ExternalStream(int(stream_ptr))

    @contextlib.contextmanager
    def use(self):
        """Enter the handle's stream and reset the per-call bump allocator."""
        self._offset = 0
        self._overflow = []
        try:
            if self._stream is None:
                yield self
            else:
                with self._stream:
                    yield self
        finally:
            self._overflow = []


_HANDLES = {}
_IDS = itertools.count(1)


def create():
    """``custatevecCreate`` -> opaque handle (an int)."""
    hid = next(_IDS)
    _HANDLES[hid] = _Handle()
    return hid


def destroy(handle):
    """``custatevecDestroy``."""
    _HANDLES.pop(int(handle), None)


def get_handle(handle):
    if isinstance(handle, _Handle):
        return handle
    try:
        return _HANDLES[int(handle)]
    except KeyError:
        raise ValueError(f"invalid bluesv handle {handle!r}") from None


def get_version():
    """``custatevecGetVersion``."""
    return VERSION


def get_default_workspace_size(handle):
    """``custatevecGetDefaultWorkspaceSize``."""
    return get_handle(handle).default_workspace_size


def set_workspace(handle, workspace, workspace_size):
    """``custatevecSetWorkspace``."""
    get_handle(handle).set_workspace(workspace, workspace_size)


def set_stream(handle, stream):
    """``custatevecSetStream``."""
    get_handle(handle).set_stream(stream)
