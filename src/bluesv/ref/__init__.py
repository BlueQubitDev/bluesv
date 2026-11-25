"""bluesv.ref -- pure-NumPy reference model of cuStateVec's core semantics.

This package is the *oracle* for every later milestone: it encodes the exact
bit ordering, control, adjoint, layout, theta-sign, normalization and output
ordering conventions of NVIDIA cuStateVec, each one validated differentially
against the real library (see ``src/bluesv/tests/``).

State vectors are 1-D NumPy arrays of ``complex64``/``complex128`` with
``2**n_index_bits`` entries, little-endian (index bit 0 == qubit 0).  All gate
ops mutate the array in place, matching the C API.
"""

from .apply import (
    apply_generalized_permutation_matrix,
    apply_matrix,
    apply_pauli_rotation,
    check_compute_type,
    matrix_from_buffer,
)
from .enums import (
    Collapse,
    CollapseOp,
    ComputeType,
    DeviceNetworkType,
    MatrixLayout,
    MatrixType,
    Pauli,
    SamplerOutput,
    StateVectorType,
)
from .expectation import compute_expectation, compute_expectations_on_pauli_basis
from .indexing import deposit_bits, extract_bits, group_indices
from .initialize import initialize_state_vector
from .measure import (
    abs2sum_array,
    abs2sum_on_z_basis,
    batch_measure,
    collapse_by_bit_string,
    collapse_on_z_basis,
    measure_on_z_basis,
)
from .permute import multi_device_swap_index_bits, swap_index_bits
from .sampler import Sampler

__all__ = [
    # enums
    "Collapse",
    "CollapseOp",
    "ComputeType",
    "DeviceNetworkType",
    "MatrixLayout",
    "MatrixType",
    "Pauli",
    "SamplerOutput",
    "StateVectorType",
    # gate application
    "apply_matrix",
    "apply_generalized_permutation_matrix",
    "apply_pauli_rotation",
    "matrix_from_buffer",
    "check_compute_type",
    # measurement
    "abs2sum_on_z_basis",
    "abs2sum_array",
    "collapse_on_z_basis",
    "collapse_by_bit_string",
    "measure_on_z_basis",
    "batch_measure",
    # index-bit permutation
    "swap_index_bits",
    "multi_device_swap_index_bits",
    # sampler
    "Sampler",
    # expectation
    "compute_expectation",
    "compute_expectations_on_pauli_basis",
    # init
    "initialize_state_vector",
    # indexing helpers
    "deposit_bits",
    "extract_bits",
    "group_indices",
]
