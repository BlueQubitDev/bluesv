"""A drop-in stand-in for ``cuquantum.custatevec``, backed by :mod:`bluesv.gpu`.

This module reproduces the exact surface the ``cuquantum-benchmarks`` 0.3.2
``api``-mode benchmarks touch (NOTES_benchmarks.md section A): 14 functions and
2 enums.  It is *not* a general-purpose binding -- it is the marshalling layer
between the cython binding's "anything goes" argument conventions and
:mod:`bluesv.gpu.api`, which wants Python sequences and CuPy arrays.

Three conventions the real cython binding accepts and ``bluesv.gpu`` does not,
all reproduced here:

* ``targets`` / ``controls`` may be a **raw host pointer** to an ``int32``
  array (``apply_matrix``) *or* a Python tuple
  (``apply_generalized_permutation_matrix``).
* ``permutation`` / ``diagonals`` / the gate matrix may be a raw pointer to
  **host or device** memory (the ``--location`` family of flags).  We probe
  with ``cudaPointerGetAttributes`` and wrap device pointers as CuPy arrays,
  because ``bluesv.gpu`` reads a bare int as host memory
  (README.md, "Notes for the benchmark shim").
* ``bit_strings`` / ``randnums`` are raw **host** pointers.

Everything else is passed straight through, so the timed call is
``bluesv.gpu.api`` doing the real work on the caller's stream.
"""

from __future__ import annotations

import ctypes

import numpy as np

import cupy as cp
from cupy.cuda import runtime as _rt

from bluesv.gpu import api as _api
from bluesv.gpu import multisv as _multisv
from bluesv.ref.enums import (  # noqa: F401
    DeviceNetworkType,
    MatrixLayout,
    SamplerOutput,
)

__all__ = [
    "DeviceNetworkType", "MatrixLayout", "SamplerOutput",
    "create", "destroy", "set_stream", "get_version",
    "apply_matrix", "apply_matrix_get_workspace_size",
    "apply_generalized_permutation_matrix",
    "apply_generalized_permutation_matrix_get_workspace_size",
    "sampler_create", "sampler_preprocess", "sampler_sample", "sampler_destroy",
    "set_workspace", "get_default_workspace_size",
    "swap_index_bits",
    "multi_device_swap_index_bits",
]

#: marker: `import cuquantum.custatevec` gave you bluesv, not NVIDIA
__bluesv_shim__ = True

_CUDA_DTYPE = {4: np.complex64, 5: np.complex128}


def _is_null(p):
    return p is None or (isinstance(p, (int, np.integer)) and int(p) == 0)


def _is_device_ptr(p):
    """True if ``p`` is a device address (``cudaPointerGetAttributes`` probe)."""
    try:
        return int(_rt.pointerGetAttributes(int(p)).devicePointer) != 0
    except Exception:  # unregistered host memory on some CUDA versions
        return False


def _wrap_device(ptr, count, dtype):
    """View ``count`` ``dtype`` elements of device memory as a CuPy array."""
    dtype = np.dtype(dtype)
    mem = cp.cuda.UnownedMemory(int(ptr), count * dtype.itemsize, None)
    return cp.ndarray((count,), dtype=dtype, memptr=cp.cuda.MemoryPointer(mem, 0))


_CTYPE = {
    np.dtype(np.int32): ctypes.c_int32,
    np.dtype(np.int64): ctypes.c_int64,
    np.dtype(np.float32): ctypes.c_float,
    np.dtype(np.float64): ctypes.c_double,
}


def _host(ptr, count, dtype):
    """View ``count`` ``dtype`` elements of host memory as a NumPy array.

    Complex dtypes are read as 2x their real component and re-viewed, since
    ``ctypes`` has no complex type.
    """
    dtype = np.dtype(dtype)
    if np.issubdtype(dtype, np.complexfloating):
        real = np.dtype(np.float32 if dtype.itemsize == 8 else np.float64)
        return _host(ptr, 2 * count, real).view(dtype)
    buf = (_CTYPE[dtype] * count).from_address(int(ptr))
    return np.ctypeslib.as_array(buf)


def _buffer(obj, count, dtype):
    """Marshal a pointer-or-sequence argument into a NumPy / CuPy array.

    Host pointers become NumPy views, device pointers become CuPy arrays --
    which is exactly the discrimination ``bluesv.gpu`` cannot make on its own.
    """
    if obj is None or isinstance(obj, (np.ndarray, cp.ndarray)):
        return obj
    if isinstance(obj, (list, tuple)):
        return np.asarray(obj, dtype=dtype)
    if _is_device_ptr(obj):
        return _wrap_device(obj, count, dtype)
    return _host(obj, count, dtype)


def _index_list(obj, count):
    """``targets`` / ``controls``: a tuple, or a host pointer to ``int32``."""
    count = int(count)
    if count == 0:
        return []
    if isinstance(obj, (list, tuple)):
        return [int(v) for v in obj[:count]]
    if isinstance(obj, np.ndarray):
        return [int(v) for v in obj.reshape(-1)[:count]]
    if _is_null(obj):
        return []
    return [int(v) for v in _host(obj, count, np.int32)]


# ------------------------------------------------------------------ handle

create = _api.create
destroy = _api.destroy
set_stream = _api.set_stream
get_version = _api.get_version
set_workspace = _api.set_workspace
get_default_workspace_size = _api.get_default_workspace_size


# -------------------------------------------------------------- apply_matrix

def apply_matrix_get_workspace_size(
        handle, sv_data_type, n_index_bits, matrix, matrix_data_type, layout,
        adjoint, n_targets, n_controls, compute_type):
    return _api.apply_matrix_get_workspace_size(
        handle, sv_data_type, n_index_bits, matrix, matrix_data_type, layout,
        adjoint, n_targets, n_controls, compute_type)


def apply_matrix(
        handle, sv, sv_data_type, n_index_bits, matrix, matrix_data_type,
        layout, adjoint, targets, n_targets, controls, control_bit_values,
        n_controls, compute_type, extra_workspace=0,
        extra_workspace_size_in_bytes=0):
    dim = 1 << int(n_targets)
    mat = _buffer(matrix, dim * dim, _CUDA_DTYPE[int(matrix_data_type)])
    return _api.apply_matrix(
        handle, sv, sv_data_type, n_index_bits, mat, matrix_data_type, layout,
        adjoint, _index_list(targets, n_targets), n_targets,
        _index_list(controls, n_controls),
        _index_list(control_bit_values, n_controls), n_controls, compute_type,
        extra_workspace, extra_workspace_size_in_bytes)


# ------------------------------------ apply_generalized_permutation_matrix

def apply_generalized_permutation_matrix_get_workspace_size(
        handle, sv_data_type, n_index_bits, permutation, diagonals,
        diagonals_data_type, targets, n_targets, n_controls):
    return _api.apply_generalized_permutation_matrix_get_workspace_size(
        handle, sv_data_type, n_index_bits, permutation, diagonals,
        diagonals_data_type, targets, n_targets, n_controls)


def apply_generalized_permutation_matrix(
        handle, sv, sv_data_type, n_index_bits, permutation, diagonals,
        diagonals_data_type, adjoint, targets, n_targets, controls,
        control_bit_values, n_controls, extra_workspace=0,
        extra_workspace_size_in_bytes=0):
    dim = 1 << int(n_targets)
    perm = None if _is_null(permutation) else _buffer(
        permutation, dim, np.int64)
    diag = None if _is_null(diagonals) else _buffer(
        diagonals, dim, _CUDA_DTYPE[int(diagonals_data_type)])
    return _api.apply_generalized_permutation_matrix(
        handle, sv, sv_data_type, n_index_bits, perm, diag,
        diagonals_data_type, adjoint, _index_list(targets, n_targets),
        n_targets, _index_list(controls, n_controls),
        _index_list(control_bit_values, n_controls), n_controls,
        extra_workspace, extra_workspace_size_in_bytes)


# ---------------------------------------------------------- swap_index_bits

def swap_index_bits(handle, sv, sv_data_type, n_index_bits, swapped_bits,
                    n_swapped_bits, mask_bit_string, mask_ordering, mask_len):
    n = int(n_swapped_bits)
    if isinstance(swapped_bits, (list, tuple, np.ndarray)):
        pairs = [(int(a), int(b)) for a, b in list(swapped_bits)[:n]]
    else:  # host pointer to n pairs of int32 (the binding's int2 array)
        flat = _host(swapped_bits, 2 * n, np.int32) if n else ()
        pairs = [(int(flat[2 * j]), int(flat[2 * j + 1])) for j in range(n)]
    return _api.swap_index_bits(
        handle, sv, sv_data_type, n_index_bits, pairs, n,
        _index_list(mask_bit_string, mask_len),
        _index_list(mask_ordering, mask_len), mask_len)


def multi_device_swap_index_bits(
        handles, n_handles, sub_svs, sv_data_type, n_global_index_bits,
        n_local_index_bits, swapped_bits, n_swapped_bits, mask_bit_string,
        mask_ordering, mask_len, device_network_type):
    nh = int(n_handles)
    if not isinstance(handles, (list, tuple, np.ndarray)):
        # host pointer to an array of nh handles (intptr_t)
        handles = [int(h) for h in _host(handles, nh, np.int64)] if nh else []
    n_sub = 1 << int(n_global_index_bits) if int(n_global_index_bits) else 1
    if not isinstance(sub_svs, (list, tuple, np.ndarray)):
        # host pointer to an array of n_sub device pointers
        sub_svs = [int(p) for p in _host(sub_svs, n_sub, np.int64)]
    n = int(n_swapped_bits)
    if isinstance(swapped_bits, (list, tuple, np.ndarray)):
        pairs = [(int(a), int(b)) for a, b in list(swapped_bits)[:n]]
    else:  # host pointer to n pairs of int32 (the binding's int2 array)
        flat = _host(swapped_bits, 2 * n, np.int32) if n else ()
        pairs = [(int(flat[2 * j]), int(flat[2 * j + 1])) for j in range(n)]
    return _multisv.multi_device_swap_index_bits(
        handles, nh, sub_svs, sv_data_type, n_global_index_bits,
        n_local_index_bits, pairs, n, _index_list(mask_bit_string, mask_len),
        _index_list(mask_ordering, mask_len), mask_len, device_network_type)


# ------------------------------------------------------------------ sampler

sampler_create = _api.sampler_create
sampler_preprocess = _api.sampler_preprocess
sampler_destroy = _api.sampler_destroy


def sampler_sample(handle, sampler, bit_strings, bit_ordering, bit_string_len,
                   randnums, n_shots, output):
    rnd = randnums if isinstance(randnums, np.ndarray) else _host(
        randnums, int(n_shots), np.float64)
    return _api.sampler_sample(
        handle, sampler, bit_strings, _index_list(bit_ordering, bit_string_len),
        bit_string_len, rnd, n_shots, output)
