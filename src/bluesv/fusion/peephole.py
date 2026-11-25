"""The same-pair peephole: compose runs of ops on the same <= 2 qubits at the
head of :func:`bluesv.fusion.fuse`, keeping only the runs
that compose to a diagonal record.

:func:`bluesv.fusion.cluster._is_diagonal` judges each *record*, so a
``CNOT . Rz . CNOT`` -- the ZZ phase of every qaoa cost edge, and the shape of
any controlled phase written out in CNOTs -- reaches the planner as two dense
records around a diagonal one, and the cluster holding it is dense.  Composed
first, the three are one 2-qubit record ``diag(-i, i, i, -i)``-like, which the
planner then classifies as diagonal and lets commute (section 3.4c).  On the
suite's qaoa at n = 30 this takes cap-4 fusion from 170 records to 109 (101 of
them diagonal).

Only a diagonal result is kept.  Composing whole groups nearly doubled the
cap-4 records of the blog's random circuits (a U3 layer and a CZ brickwork
per depth unit: 357 -> 650 at n = 30, depth 100): each CZ started a group
and folded the next layer's U3s into it, so the planner got dense 2-qubit
blocks instead of a diagonal CZ moment it could reorder (M5d).  What is
composed is a group's longest *prefix* with a diagonal product, not the whole
group: a qubit's last cost edge in a qaoa layer takes in that qubit's ``Rx``
mixer, and rejecting the whole group would leave its CNOTs dense (random-angle
qaoa p = 5, n = 30: 534 records with the prefix, 612 without).  The price is
the few records whole-group composition saved on suite qft, iqft and random.

The prefix is looked for only in the group's leading run of generalized
permutations (one nonzero per row and column: Rz, T, CZ, X, a CNOT's target,
-I), told apart by each record's own nonzero pattern before any matrix work;
peeled controls do not change it.  Products of these stay generalized
permutations, and a dense member after them leaves the product non-diagonal
until a later dense member undoes it, so the run is all that is composed.  A
random circuit's groups (a CZ, then dense U3s) thereby cost one cheap test per
member instead of a composition that was always thrown away (blog random
n = 30, depth 100: cap-4 lowering 0.19 s without the peephole, 0.31 s
composing every member, 0.20 s now).  The price is runs that cancel through
dense gates (``H . H``, ``U . U^dagger``), which are no longer composed: one
``CZ . H . H`` on suite random at n = 30, which the planner fuses anyway.

The walk is order-preserving.  An op joins the latest group on its qubits when
that group is the latest on *every* qubit the op touches (or the others have
not been touched yet) and the union stays within ``max_qubits``.  Moving the op
back to that group's position is then legal: nothing in between touches any of
its qubits.  A diagonal prefix is emitted at its first member's position;
every other op keeps its own, so the rest of a group stays in input order
relative to its prefix, to each other and to everything else.
"""

from __future__ import annotations

import math

import numpy as np

from .cluster import _DIAG_ATOL, _is_diagonal
from .compose import compose_cluster, dense_from_controlled

__all__ = ["peephole"]


def _is_gen_perm(matrix):
    """Has this record's target matrix one entry above :data:`_DIAG_ATOL` per
    row and column?  A unitary has at least one in each, so counting them all
    is enough."""
    a = np.asarray(matrix)
    return int(np.count_nonzero(np.abs(a) > _DIAG_ATOL)) == math.isqrt(a.size)


def peephole(ops, max_qubits=2):
    """Compose runs of adjacent ops on the same ``<= max_qubits`` qubits, as
    far as they compose to a diagonal matrix.

    ``ops`` in and out are lowered records ``(matrix, targets, controls,
    control_values)``.  The longest prefix of at least two generalized
    permutations of each run whose product is diagonal is emitted as one dense
    complex128 record over the sorted qubits it touches with no controls, and
    :func:`fuse` casts it to the run dtype at emit like any other.  Every other
    op is re-emitted as the same record object (peeled controls intact) in
    input order.  Ops wider than ``max_qubits`` pass through and act as a
    barrier on their qubits.
    """
    groups = []        # [member indices, sorted qubit list]
    last = {}          # qubit -> index of the latest group touching it
    for i, (_, targets, controls, _) in enumerate(ops):
        qubits = list(targets) + list(controls)
        latest = {last.get(q) for q in qubits} - {None}
        if len(qubits) <= max_qubits and len(latest) == 1:
            j = latest.pop()
            union = set(groups[j][1]) | set(qubits)
            if len(union) <= max_qubits:
                groups[j][0].append(i)
                groups[j][1] = sorted(union)
                for q in qubits:
                    last[q] = j
                continue
        groups.append([[i], sorted(qubits)])
        for q in qubits:
            last[q] = len(groups) - 1

    out = list(ops)    # None marks a member folded into its group's first slot
    gen_perm = {}      # matrix bytes -> _is_gen_perm (circuits repeat gates)
    for members, qubits in groups:
        if len(members) == 1:
            continue
        run = []           # the leading generalized permutations
        for i in members:
            key = np.asarray(ops[i][0]).tobytes()
            if key not in gen_perm:
                gen_perm[key] = _is_gen_perm(ops[i][0])
            if not gen_perm[key]:
                break
            run.append(i)
        if len(run) < 2:
            continue
        mats = []
        u, prefix, diag = None, 1, None
        for n, i in enumerate(run):
            matrix, targets, controls, values = ops[i]
            mats.append(dense_from_controlled(matrix, targets, controls, values))
            member = compose_cluster(mats[-1:], qubits)
            u = member if u is None else member @ u
            if n and _is_diagonal(u):
                prefix, diag = n + 1, u
        if diag is None:
            continue
        touched = sorted({q for _, member_qubits in mats[:prefix]
                          for q in member_qubits})
        if touched != qubits:
            # the group grew past its prefix, as in Rz(0) T(0) CNOT(0, 1)
            diag = compose_cluster(mats[:prefix], touched)
        # any op between two members is off the later member's qubits, so
        # pulling the prefix back to the first member's slot only commutes it
        out[members[0]] = (np.ascontiguousarray(diag).reshape(-1), touched, [], [])
        for i in members[1:prefix]:
            out[i] = None
    return [record for record in out if record is not None]
