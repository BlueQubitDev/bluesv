"""Enumerations mirroring cuStateVec's C enums (values verified against v1.6.0 / 24.08)."""

from enum import IntEnum


class MatrixLayout(IntEnum):
    """``custatevecMatrixLayout_t``.

    Describes how the caller's flat matrix buffer is laid out in memory.
    """

    COL = 0
    ROW = 1


class MatrixType(IntEnum):
    """``custatevecMatrixType_t``."""

    GENERAL = 0
    UNITARY = 1
    HERMITIAN = 2


class ComputeType(IntEnum):
    """``custatevecComputeType_t`` (a.k.a. ``cutensornetComputeType_t`` values)."""

    COMPUTE_DEFAULT = 0
    COMPUTE_32F = 1 << 2
    COMPUTE_64F = 1 << 4
    COMPUTE_TF32 = 1 << 12


class Pauli(IntEnum):
    """``custatevecPauli_t``."""

    I = 0
    X = 1
    Y = 2
    Z = 3


class CollapseOp(IntEnum):
    """``custatevecCollapseOp_t``.

    NOTE: cuStateVec 1.6.0 defines exactly two collapse modes.  There is no
    ``RESET`` mode in the C API -- "reset" is expressed by the caller as
    :func:`~bluesv.ref.measure.collapse_by_bit_string` onto the all-zero bit
    string (see :data:`Collapse` alias and README).
    """

    NONE = 0
    NORMALIZE_AND_ZERO = 1


#: cuquantum's Python layer exposes the same enum under the name ``Collapse``.
Collapse = CollapseOp


class SamplerOutput(IntEnum):
    """``custatevecSamplerOutput_t``."""

    RANDNUM_ORDER = 0
    ASCENDING_ORDER = 1


class StateVectorType(IntEnum):
    """``custatevecStateVectorType_t``."""

    ZERO = 0
    UNIFORM = 1
    GHZ = 2
    W = 3


class DeviceNetworkType(IntEnum):
    """``custatevecDeviceNetworkType_t``.

    A topology hint to ``multi_device_swap_index_bits``.  Probed to have no
    observable effect: SWITCH and FULLMESH produce bit-identical results,
    so bluesv validates and ignores it.
    """

    SWITCH = 1
    FULLMESH = 2
