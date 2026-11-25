"""Compilation and lookup of the bluesv CUDA kernels.

One process-wide ``cupy.RawModule`` holds every kernel.  Templated entry
points are instantiated through ``name_expressions``; :func:`kernel` resolves a
(name, template-argument) pair to a ``cupy.RawKernel``.
"""

from __future__ import annotations

import functools

import numpy as np

import cupy as cp

from ._source import CUDA_SOURCE

#: element type name per state-vector dtype
_T = {
    np.dtype(np.complex64): "float",
    np.dtype(np.complex128): "double",
}

#: largest k handled by the one-thread-per-group register kernel.  Above this
#: the static shared gate matrix would blow the 48 KiB block limit (k=6/C128
#: needs 64 KiB) and register pressure spills; measured on an A100, the
#: register kernel beats the block-cooperative one all the way to k=5.
MAX_REGISTER_TARGETS = 5
#: largest k handled by the templated (unrolled) apply_matrix kernels
MAX_TEMPLATED_TARGETS = 6
#: largest k the generic apply_matrix kernel accepts (shared-memory bound)
MAX_TARGETS = 10


def _name_expressions():
    names = []
    for t in ("float", "double"):
        for k in range(1, MAX_REGISTER_TARGETS + 1):
            names.append(f"apply_matrix_small<{t}, {k}>")
            for c in ("true", "false"):
                for hc in ("true", "false"):
                    names.append(f"apply_matrix_stage<{t}, {k}, {c}, {hc}>")
        for k in range(3, MAX_TEMPLATED_TARGETS + 1):
            for ms in ("true", "false"):
                names.append(f"apply_matrix_multi<{t}, {k}, {ms}>")
        for base in (
            "apply_matrix_generic",
            "apply_diagonal",
            "apply_genperm",
            "pauli_diag",
            "pauli_pair",
            "abs2sum_z",
            "abs2sum_bins",
            "abs2_array",
            "collapse_z",
            "collapse_bs",
            "swap_index_bits",
            "mdsib_swap",
            "expect_dense",
            "expect_pauli",
            "sample_block",
            "sampler_block_sums",
        ):
            names.append(f"{base}<{t}>")
    names.append("sample_full")
    return tuple(names)


@functools.lru_cache(maxsize=1)
def module():
    """The compiled :class:`cupy.RawModule` (built once per process)."""
    return cp.RawModule(
        code=CUDA_SOURCE,
        options=("--std=c++14",),
        name_expressions=_name_expressions(),
        backend="nvrtc",
    )


@functools.lru_cache(maxsize=256)
def kernel(name):
    """Look up a kernel by its full (possibly templated) name."""
    return module().get_function(name)


def elem_type(dtype):
    """``'float'`` / ``'double'`` for a complex state-vector dtype."""
    try:
        return _T[np.dtype(dtype)]
    except KeyError:
        raise TypeError(f"unsupported state vector dtype {dtype}") from None
