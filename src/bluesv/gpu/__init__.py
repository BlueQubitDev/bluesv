"""bluesv.gpu -- milestone M1 + M2: the GPU library.

A from-scratch reimplementation of NVIDIA cuStateVec's core single-GPU
primitives as CuPy ``RawModule`` kernels driven from Python (plan section 8's
prototype path).  Function names, argument order and semantics mirror
``cuquantum.custatevec`` 1.6.0, with the conventions pinned by
:mod:`bluesv.ref`.

Two entry points:

* the module-level functions (``create``, ``apply_matrix``, ...) take raw
  device pointers for state vectors and host pointers for matrices/outputs,
  matching the C API and the future benchmark binding shim (plan section 6b);
* :class:`~bluesv.gpu.npwrap.BlueStateVec` wraps them behind NumPy arrays,
  method-for-method identical to ``src/bluesv/tests/realsv.py``, which is what the
  differential test suite drives.
"""

from .api import (
    DEFAULT_WORKSPACE_SIZE,
    VERSION,
    abs2sum_array,
    abs2sum_on_z_basis,
    apply_generalized_permutation_matrix,
    apply_generalized_permutation_matrix_get_workspace_size,
    apply_matrix,
    apply_matrix_get_workspace_size,
    apply_pauli_rotation,
    batch_measure,
    collapse_by_bit_string,
    collapse_on_z_basis,
    compute_expectation,
    compute_expectation_get_workspace_size,
    compute_expectations_on_pauli_basis,
    create,
    destroy,
    get_default_workspace_size,
    get_version,
    initialize_state_vector,
    measure_on_z_basis,
    sampler_create,
    sampler_destroy,
    sampler_get_squared_norm,
    sampler_preprocess,
    sampler_sample,
    set_stream,
    set_workspace,
    swap_index_bits,
)
from .multisv import MultiSV, multi_device_swap_index_bits
from .npwrap import BlueStateVec

__all__ = [
    "VERSION",
    "DEFAULT_WORKSPACE_SIZE",
    "BlueStateVec",
    # handle
    "create", "destroy", "get_version", "get_default_workspace_size",
    "set_workspace", "set_stream",
    # M1
    "initialize_state_vector",
    "apply_matrix", "apply_matrix_get_workspace_size",
    "apply_generalized_permutation_matrix",
    "apply_generalized_permutation_matrix_get_workspace_size",
    "sampler_create", "sampler_preprocess", "sampler_get_squared_norm",
    "sampler_sample", "sampler_destroy",
    # M2
    "apply_pauli_rotation",
    "abs2sum_on_z_basis", "abs2sum_array",
    "collapse_on_z_basis", "collapse_by_bit_string",
    "measure_on_z_basis", "batch_measure",
    "compute_expectation", "compute_expectation_get_workspace_size",
    "compute_expectations_on_pauli_basis",
    # M4a
    "swap_index_bits",
    # M4b
    "multi_device_swap_index_bits",
    "MultiSV",
]
