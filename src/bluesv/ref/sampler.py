"""Reference semantics for the cuStateVec sampler.

Verified conventions (see ``src/bluesv/tests/test_sampler.py``):

* ``preprocess`` builds the cumulative distribution of ``|amp|^2`` over the
  **linear state-vector index**, normalized by the total squared norm (the
  state vector need not be normalized).
* ``sample`` maps each ``randnum`` to the first index ``i`` with
  ``cumulative[i] > randnum`` (``np.searchsorted(..., side='right')``).
* The output bit string is packed little-endian into an ``int64``:
  output bit ``j`` = state-vector index bit ``bit_ordering[j]``.
* ``SamplerOutput.RANDNUM_ORDER`` returns one bit string per randnum, in
  randnum order.  ``ASCENDING_ORDER`` returns the same multiset **sorted by
  bit-string value** (not sorted by randnum).
"""

from __future__ import annotations

import numpy as np

from .enums import SamplerOutput
from .indexing import check_bits, extract_bits

__all__ = ["Sampler"]


class Sampler:
    """Mirrors the ``custatevecSampler*`` quintet.

    ``Sampler(sv, n_index_bits, n_max_shots)`` ~ ``custatevecSamplerCreate``;
    the object is stale after any modification of ``sv`` (call
    :meth:`preprocess` again), exactly like the real descriptor.
    """

    def __init__(self, sv, n_index_bits, n_max_shots=1 << 20):
        self._sv = np.asarray(sv)
        if self._sv.size != (1 << n_index_bits):
            raise ValueError("state vector size does not match n_index_bits")
        self.n_index_bits = int(n_index_bits)
        self.n_max_shots = int(n_max_shots)
        self._cumulative = None
        self._squared_norm = None
        #: extra-workspace size the real library reports from ``SamplerCreate``
        self.extra_workspace_size_in_bytes = 0

    # -- custatevecSamplerPreprocess -------------------------------------
    def preprocess(self):
        p = np.abs(self._sv.astype(np.complex128, copy=False)) ** 2
        self._squared_norm = float(p.sum())
        self._cumulative = np.cumsum(p) / self._squared_norm
        return self

    # -- custatevecSamplerGetSquaredNorm ---------------------------------
    def get_squared_norm(self):
        if self._squared_norm is None:
            raise RuntimeError("preprocess() must be called first")
        return self._squared_norm

    # -- custatevecSamplerSample -----------------------------------------
    def sample(self, bit_ordering, randnums, output=SamplerOutput.RANDNUM_ORDER):
        """Return an ``int64`` array of packed bit strings, one per randnum."""
        if self._cumulative is None:
            raise RuntimeError("preprocess() must be called first")
        bit_ordering = check_bits(bit_ordering, self.n_index_bits, "bit_ordering")
        randnums = np.asarray(randnums, dtype=np.float64).reshape(-1)
        if randnums.size > self.n_max_shots:
            raise ValueError("number of shots exceeds n_max_shots")
        if np.any(randnums < 0.0) or np.any(randnums >= 1.0):
            raise ValueError("randnums must be in [0, 1)")

        idx = np.searchsorted(self._cumulative, randnums, side="right")
        idx = np.minimum(idx, self._cumulative.size - 1).astype(np.int64)
        out = extract_bits(idx, bit_ordering)
        if SamplerOutput(output) == SamplerOutput.ASCENDING_ORDER:
            out = np.sort(out)
        return out.astype(np.int64, copy=False)

    # -- custatevecSamplerDestroy ----------------------------------------
    def destroy(self):
        self._cumulative = None
        self._squared_norm = None
