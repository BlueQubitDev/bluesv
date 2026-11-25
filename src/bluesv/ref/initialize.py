"""``custatevecInitializeStateVector`` reference semantics."""

from __future__ import annotations

import numpy as np

from .enums import StateVectorType

__all__ = ["initialize_state_vector"]


def initialize_state_vector(sv, n_index_bits, sv_type=StateVectorType.ZERO):
    """Initialize ``sv`` in place to ZERO / UNIFORM / GHZ / W.

    Verified against real cuStateVec (n=3 shown):

    * ZERO    -> ``|0...0>``
    * UNIFORM -> ``2**(-n/2) * sum_i |i>``
    * GHZ     -> ``(|0...0> + |1...1>) / sqrt(2)``
    * W       -> ``n**(-1/2) * sum_q |2**q>`` (one-hot indices)
    """
    sv = np.asarray(sv)
    dim = 1 << n_index_bits
    if sv.size != dim:
        raise ValueError("state vector size does not match n_index_bits")
    sv_type = StateVectorType(sv_type)
    sv[...] = 0
    if sv_type == StateVectorType.ZERO:
        sv[0] = 1
    elif sv_type == StateVectorType.UNIFORM:
        sv[...] = 1.0 / np.sqrt(dim)
    elif sv_type == StateVectorType.GHZ:
        amp = 1.0 / np.sqrt(2.0)
        sv[0] = amp
        sv[dim - 1] = amp
    elif sv_type == StateVectorType.W:
        amp = 1.0 / np.sqrt(n_index_bits)
        for q in range(n_index_bits):
            sv[1 << q] = amp
    return sv
