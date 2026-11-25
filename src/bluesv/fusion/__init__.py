"""bluesv.fusion -- greedy gate fusion over ``cirqsim``'s lowered records.

The cuStateVec division of labour puts fusion in the *caller*
(``docs/decisions/0001-custatevec-from-scratch.md`` section 1.1): one ``apply_matrix`` call is
one full read+write pass over the state vector, so fusing g neighbouring gates
into one dense k-qubit unitary divides the passes by g.  With
``bluesv.gpu.apply_matrix`` holding 78-84 % of peak bandwidth through k=4, the
saved passes are pure profit up to that cap -- see
``docs/decisions/0002-cirq-gate-fusion.md``.

The whole pass is one pure function:

    fuse(ops, nqubits, max_qubits, dtype=None, commute=None, reorder=None,
         peephole=None) -> ops

where ``ops`` in and out are lists of the lowered records
``bluesv.cirqsim.CirqRunner.compile`` builds,
``(matrix, targets, controls, control_values)``, with ``targets[0]`` the least
significant matrix index bit.  ``max_qubits=0``/``None`` returns the input
lowering unchanged; ``commute=False`` (or ``BLUESV_COMMUTE=0``) keeps fusion on
but forbids the F3 reordering, and ``peephole=False`` (or
``BLUESV_PEEPHOLE=0``) skips the same-pair pre-pass.  Nothing here imports
``cupy``, ``cirq`` or :mod:`bluesv.gpu`: fusion is host-only list-to-list work.

* :mod:`bluesv.fusion.cluster` -- the greedy, commutation-aware clustering
  (plan sections 3.4, 3.4b, 3.4c) and :func:`fuse` itself.
* :mod:`bluesv.fusion.compose` -- matrix composition in the bluesv endianness
  convention (plan sections 3.5, 3.6).
* :mod:`bluesv.fusion.peephole` -- the same-pair pre-pass :func:`fuse` runs
  first, composing runs of ops on the same <= 2 qubits as far as they
  compose to a diagonal matrix, so a CNOT.Rz.CNOT reaches the planner as one
  diagonal record.
"""

from __future__ import annotations

from .cluster import Cluster, fuse, plan_clusters
from .compose import compose_cluster, dense_from_controlled
from .peephole import peephole

__all__ = ["Cluster", "compose_cluster", "dense_from_controlled", "fuse",
           "peephole", "plan_clusters"]
