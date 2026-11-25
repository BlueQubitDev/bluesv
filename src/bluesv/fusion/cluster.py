"""The greedy clustering pass (plan sections 3.4, 3.4b + 3.4c).

One forward walk over the lowered records.  Up to F2 the walk also preserved the
input order exactly, and correctness rested on a single invariant -- *the
relative order of any two ops sharing a qubit is preserved*.  That is what qft's
CZ ladder costs us: the ladder's gates pairwise share exactly one qubit, so every
one of them closed a cluster it could have coexisted with.

**F3 (section 3.4c) relaxes the walk to the one commutation that matters**: two
lowered records may swap order when their qubit sets are disjoint, or when both
records are *diagonal* (:func:`_is_diagonal`; peeled controls preserve
diagonality, so a diagonal record is diagonal on all of ``targets + controls``).
Several open clusters may then share a qubit, as long as no *dense* member of
either touches it.  Each cluster tracks ``dense_qubits``, the union of the qubit
sets of its non-diagonal members, and the ownership invariant of section 3.4b
becomes:

    **Coexistence invariant** -- for any two distinct open clusters ``c``, ``c'``:
    ``c.dense_qubits & c'.qubits == set()`` and ``c.qubits & c'.dense_qubits ==
    set()``.

The bookkeeping is two maps: ``touch[q]`` lists every open cluster containing
``q``, and ``owner[q]`` is the unique open cluster with ``q`` in its
``dense_qubits`` (``owner[q]`` set implies ``touch[q] == [owner[q]]``).

**Why the emitted list still implements the input circuit.**  Members stay
ascending by input index, so composition inside a cluster follows input order and
the emitted sequence (clusters by :attr:`Cluster.emit_seq`, members in order) is a
permutation of the input.  Take any inverted pair ``i < j`` whose records share a
qubit ``q`` and which the permutation applies the other way round: ``j``'s cluster
emits before ``i``'s, so both clusters were open at step ``j``, and the
coexistence invariant then puts ``q`` in neither cluster's ``dense_qubits`` -- a
dense member touching ``q`` would have put it there.  Both records are therefore
diagonal, so they commute.  Bubble-sorting the emitted sequence back into input
order only ever swaps adjacent commuting pairs, so the product is unchanged.  The
weakened order invariant the tests pin is:

    for any two input ops ``i < j`` sharing a qubit, ``i``'s cluster is emitted no
    later than ``j``'s, **unless both records are diagonal**.

``commute=False`` (or ``BLUESV_COMMUTE=0``) forces every record dense, which
makes ``walls == touched``, every ``touch[q]`` a singleton and the keep-knapsack
a choice among pairwise-disjoint candidates -- i.e. it degenerates to exactly the
F2 order-preserving walk, ownership invariant and all.

The pass is split in two so both halves are testable on their own:

* :func:`plan_clusters` decides *which* input ops group together (pure
  bookkeeping over indices and qubit sets, no matrices composed);
* :func:`fuse` composes each cluster's matrix and emits the new record list.
"""

from __future__ import annotations

import bisect
import math
import os

import numpy as np

from .compose import compose_cluster, dense_from_controlled

__all__ = ["Cluster", "fuse", "plan_clusters"]

#: Off-diagonal magnitude a record may carry and still count as diagonal.
#: Absolute is the right kind of tolerance here: the entries are unitary-bounded,
#: and Cirq's analytic diagonal gates (Z/S/T/rz/CZPowGate, and controlled
#: versions of them) lower to *exactly* diagonal matrices, so this only ever
#: absorbs rounding.  A misclassification perturbs the emitted unitary by about
#: the commutator norm, i.e. by ~1e-12, well under the 1e-10 oracle tolerance.
_DIAG_ATOL = 1e-12

#: Cap on simultaneously open clusters (section 3.4c).  Coexistence is what makes
#: an all-diagonal circuit able to leave clusters open forever, which is the only
#: superlinear path in the walk; past this many, the least recently touched
#: cluster is closed.  Not reached by any benchmark workload, but the headroom is
#: not large: qft peaks at 22 open clusters at 20 qubits and **47 at 30**, so a
#: qft much past n=30 would start evicting.  Eviction only costs fusion quality,
#: never correctness -- but if a wider run fuses worse than expected, look here
#: first (see `docs/RESULTS_benchmarks_gpu.md`).
_MAX_OPEN = 64


def _env_flag(name):
    """A ``BLUESV_*`` switch: on unless set to 0/false/no/off (any case)."""
    raw = os.environ.get(name, "").strip().lower()
    if raw in ("", "1", "true", "yes", "on"):
        return True
    if raw in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name}={raw!r}: use 1/0, true/false, yes/no or on/off")


def _commute_default():
    """``BLUESV_COMMUTE=0`` restores the F2 order-preserving walk (section 3.7)."""
    return _env_flag("BLUESV_COMMUTE")


def _reorder_default():
    """``BLUESV_DIAG_REORDER=0`` disables the diagonal-run reorder (M5d)."""
    return _env_flag("BLUESV_DIAG_REORDER")


def _peephole_default():
    """``BLUESV_PEEPHOLE=0`` skips the same-pair peephole."""
    return _env_flag("BLUESV_PEEPHOLE")


def _is_diagonal(matrix):
    """Is this record's target matrix diagonal to :data:`_DIAG_ATOL`?

    ``matrix`` is a flat row-major ``4^m`` buffer (or a ``2^m x 2^m`` array), so
    this is a ``4^m`` scan with ``m <= max_qubits``; :func:`plan_clusters` only
    ever calls it on records narrow enough to fuse.  Per-qubit block-diagonality
    (a CNOT is diagonal on its control) is deliberately *not* exploited -- the
    all-or-nothing test is what makes the commutation argument a one-liner.
    """
    a = np.asarray(matrix)
    dim = math.isqrt(a.size)
    off = np.abs(a.reshape(dim, dim))
    np.fill_diagonal(off, 0.0)  # one temporary, in-place mask: this is per raw op
    return bool(off.max() <= _DIAG_ATOL)


class Cluster:
    """A group of input ops that will be emitted as one record.

    ``members`` are indices into the input op list, in application order;
    ``qubits`` is the set of state-vector index bits the cluster acts on (targets
    *and* controls, see plan section 3.6).  The record is emitted at the position
    of the last member.

    ``dense_qubits`` (section 3.4c) is the union of the qubit sets of the
    *non-diagonal* members -- the qubits on which this cluster refuses to
    coexist with another open one.  ``last_touch`` is the input index of the most
    recent absorb, used only for the :data:`_MAX_OPEN` eviction.

    ``merged_into`` is set when another cluster took this one's members over
    (section 3.4b); such clusters emit nothing.
    """

    __slots__ = ("members", "qubits", "dense_qubits", "last_touch", "merged_into",
                 "emit_seq")

    def __init__(self, index, qubits, dense):
        self.members = [index]
        self.qubits = set(qubits)
        self.dense_qubits = set(qubits) if dense else set()
        self.last_touch = index
        self.merged_into = None
        self.emit_seq = index

    def absorb(self, index, qubits, dense):
        # insort, not append: the diagonal-run reorder (M5d) may place a
        # lower-index diagonal op after a higher-index one from the same run,
        # and composition follows the members list, which must stay in input
        # order (the reorder only ever inverts diagonal-diagonal pairs, which
        # commute, so sorted composition is still the circuit's product).
        bisect.insort(self.members, index)
        self.qubits.update(qubits)
        if dense:
            self.dense_qubits.update(qubits)
        self.last_touch = max(self.last_touch, index)

    def take_over(self, other):
        """Merge ``other`` into ``self``; the two must coexist (see the module
        docstring), i.e. share only qubits neither is dense on.

        Members are kept sorted by input index.  Interleaved members of the two
        clusters either act on disjoint qubits or are both diagonal, so they
        commute and the composition order does not change the matrix -- but input
        order keeps it deterministic, and the emitted-order argument needs it.
        """
        self.members = sorted(self.members + other.members)
        self.qubits |= other.qubits
        self.dense_qubits |= other.dense_qubits
        self.last_touch = max(self.last_touch, other.last_touch)
        other.merged_into = self

    @property
    def emit_at(self):
        """Input position of this cluster's last member.

        Emission order is :attr:`emit_seq` (the *processing* step of the last
        placement), not this: the diagonal-run reorder may place a lower-index
        diagonal op after a higher-index one, and only the processing order
        carries the walk's ordering guarantees.  The two coincide whenever no
        run was reordered.
        """
        return self.members[-1]

    def __repr__(self):  # pragma: no cover - debugging aid
        return (f"Cluster(members={self.members}, qubits={sorted(self.qubits)}, "
                f"dense={sorted(self.dense_qubits)})")


def _op_qubits(record):
    """All state-vector index bits an op touches: targets then controls."""
    _, targets, controls, _ = record
    return list(targets) + list(controls)


#: Partial-merge keep-heuristic (plan section 3.4b).  ``False`` = cheapest-first
#: (keep the clusters that add the fewest new qubits, i.e. keep as *many* as fit,
#: since each cluster not kept costs one emitted record); ``True`` = keep the
#: widest clusters first.  Measured at cap 4 on the nine benchmark workloads at
#: 20 qubits, fused op counts (cheapest / widest): qft 91/90, iqft 82/77,
#: ghz 7/7, hidden_shift 10/10, qaoa 79/95, qpe 79/79, quantum_volume 107/108,
#: random 56/57, simon 9/11 -- cheapest-first wins the total (520 vs 534) and
#: wins qaoa, the largest circuit, by 16 records, so it is the default.
_KEEP_WIDEST_FIRST = False


def _clusters_to_keep(touched, qubits, max_qubits):
    """Split ``touched`` into (merge into the op's cluster, do not).

    Candidates may now overlap each other (diagonally), so the cost of keeping
    cluster ``c`` is *marginal* against the qubits already committed rather than
    the static ``|c.qubits - Q|``: pick the cheapest candidate against the running
    union, keep it if the union still fits the cap, repeat.  Ties break on the
    first member index so the result never depends on set iteration order.

    On pairwise-disjoint candidates -- every case before section 3.4c, and every
    case again under ``commute=False`` -- marginal cost equals the static cost
    and never changes as the union grows, so this reproduces the F2 one-pass
    greedy knapsack exactly, including which candidates it skips over.
    """
    union = set(qubits)
    keep, drop, rest = [], [], list(touched)
    while rest:
        rest.sort(key=lambda c: (len(c.qubits - union), c.members[0]),
                  reverse=_KEEP_WIDEST_FIRST)
        c = rest.pop(0)
        if len(union | c.qubits) <= max_qubits:
            union |= c.qubits
            keep.append(c)
        else:
            drop.append(c)
    keep.sort(key=lambda c: c.members[0])
    return keep, drop


def plan_clusters(ops, nqubits, max_qubits, on_step=None, commute=None,
                  reorder=None):
    """Group ``ops`` greedily into clusters of at most ``max_qubits`` qubits.

    Returns the clusters **in emission order** (sorted by
    :attr:`Cluster.emit_seq`, the processing step of each cluster's last
    placement).  Every input op belongs to exactly one cluster.
    A cluster with a single member may exceed ``max_qubits`` -- that is the
    plan-section-3.6 standalone case, an op too wide to fuse, which
    :func:`fuse` re-emits verbatim (keeping its peeled controls) and which acts
    as a barrier on all of its qubits.

    Per op, with qubit set ``Q``, diagonal flag ``d`` and ``C`` = the open
    clusters (``touched``) containing any of ``Q``:

    1. ``|Q| > cap`` -> close all of ``C``, emit the op standalone.
    2. ``d`` false (a dense op): every cluster of ``C`` must either join the op's
       cluster or be emitted before it, so keep as much of ``C`` as fits
       (:func:`_clusters_to_keep`), merge that, close the rest.  With ``|C| <= 1``
       this is section 3.4's plain absorb.
    3. ``d`` true (a diagonal op): the *walls*, ``{c in C : c.dense_qubits & Q}``,
       are the only clusters that must merge-or-close; the rest of ``C`` already
       commutes with the op.  Run the same keep-knapsack over all of ``C``; walls
       that are not kept close, and **clusters that are not walls and not kept
       stay open**.  That is the whole of F3: it is what lets a CZ ladder pile
       phase gates into several coexisting clusters.

    ``commute`` selects the relation: ``None`` reads :func:`_commute_default`,
    ``False`` forces every record dense and reproduces the F2 walk bit for bit.

    ``reorder`` (default ``None`` = read ``BLUESV_DIAG_REORDER``) enables the
    diagonal-run reorder -- see :func:`fuse`; forced off under
    ``commute=False``.

    ``nqubits`` is accepted for symmetry with :func:`fuse` (and to validate the
    records); the algorithm itself only needs the per-op qubit sets.

    ``on_step``, if given, is called as ``on_step(i, open_clusters, owner)`` with
    fresh copies after each input op is placed -- the hook ``test_fusion.py`` uses
    to sweep the full coexistence invariant without re-implementing the walk.  The
    pass itself never reads it.
    """
    if commute is None:
        commute = _commute_default()
    if reorder is None:
        reorder = _reorder_default()
    reorder = reorder and commute

    clusters = []                # every cluster ever opened, in creation order
    open_clusters = []           # clusters that may still absorb
    touch = {}                   # qubit -> open clusters containing it
    owner = {}                   # qubit -> the open cluster that is dense on it

    def register(cluster):
        for q in cluster.qubits:
            touch.setdefault(q, []).append(cluster)
        for q in cluster.dense_qubits:
            owner[q] = cluster

    def unregister(cluster):
        for q in cluster.qubits:
            holders = touch[q]
            holders.remove(cluster)
            if not holders:
                del touch[q]
        for q in cluster.dense_qubits:
            del owner[q]

    def close(cluster):
        open_clusters.remove(cluster)
        unregister(cluster)

    op_qubits = []
    op_diag = []                 # diagonal, narrow enough to fuse, commute on
    for i, record in enumerate(ops):
        qubits = _op_qubits(record)
        if len(set(qubits)) != len(qubits):
            raise ValueError(f"op {i} repeats a qubit: {qubits}")
        if any(q < 0 or q >= nqubits for q in qubits):
            raise ValueError(f"op {i} touches a qubit outside 0..{nqubits - 1}")
        op_qubits.append(qubits)
        op_diag.append(commute and len(qubits) <= max_qubits
                       and _is_diagonal(record[0]))

    step = 0                     # processing order, the emission-order key

    def place(i):
        nonlocal step
        qubits = op_qubits[i]
        # The coexistence invariant that makes merging order-safe (section 3.4c),
        # checked by size: `register` puts every dense qubit of every open cluster
        # in `owner`, so the sizes can only agree if the dense sets are pairwise
        # disjoint, and a singleton `touch[q]` under each of them says no other
        # open cluster reaches into one.  O(#open + nqubits) per op; the full
        # sweep is in test_fusion.py.
        assert sum(len(c.dense_qubits) for c in open_clusters) == len(owner)
        assert all(len(touch[q]) == 1 for q in owner)

        touched = []
        for q in qubits:
            for c in touch.get(q, ()):
                if c not in touched:
                    touched.append(c)

        if len(qubits) > max_qubits:
            # too wide to fuse: a barrier on all of its qubits (section 3.6).
            # Classification is skipped -- a standalone cluster never goes on the
            # open list, so its diagonality could not matter, and the matrix here
            # is the only one in the pass that is not bounded by the cap.
            for c in touched:
                close(c)
            host = Cluster(i, qubits, True)
            clusters.append(host)
        else:
            dense = not op_diag[i]
            if dense:
                # 2. every cluster on Q must join this op's or be emitted first
                may_stay = ()
            else:
                # 3. only the walls must; the rest already commutes with us, so
                # it may keep absorbing alongside the cluster this op lands in
                qset = set(qubits)
                may_stay = [c for c in touched if not c.dense_qubits & qset]
            keep, drop = _clusters_to_keep(touched, qubits, max_qubits)
            for c in drop:
                if c not in may_stay:
                    close(c)
            for c in keep:
                unregister(c)
            if keep:
                host = keep[0]
                for c in keep[1:]:
                    host.take_over(c)
                    open_clusters.remove(c)
                host.absorb(i, qubits, dense)
            else:
                host = Cluster(i, qubits, dense)
                clusters.append(host)
                open_clusters.append(host)
            register(host)

            # the only unbounded growth path: an all-diagonal stretch never
            # forces anything closed.  Evict least-recently-touched first; the
            # tie-break keeps it independent of list order.
            while len(open_clusters) > _MAX_OPEN:
                close(min(open_clusters,
                          key=lambda c: (c.last_touch, c.members[0])))

        host.emit_seq = step
        step += 1

        if on_step is not None:
            on_step(i, list(open_clusters), dict(owner))

    def fits_whole(i):
        """Would op ``i`` merge every open cluster it touches, closing none?

        True iff the union of its qubits and all touched clusters' qubits fits
        the cap -- then :func:`_clusters_to_keep` keeps everything and the op
        is a pure merge.
        """
        union = set(op_qubits[i])
        for q in op_qubits[i]:
            for c in touch.get(q, ()):
                union |= c.qubits
                if len(union) > max_qubits:
                    return False
        return len(union) <= max_qubits

    # Diagonal-run reorder (M5d).  A maximal run of consecutive diagonal
    # records commutes pairwise, so any processing order implements the same
    # circuit; `place` keeps members sorted by input index, so composition and
    # emission order never see the permutation (it only ever inverts
    # diagonal-diagonal pairs, which the weakened order invariant allows).
    # Within a run, ops that are pure merges go first: on a brickwork CZ
    # moment this lets cz(0,1)-style pair-mergers build cap-wide blocks before
    # the straddling cz(3,4) arrives, so the straddler closes two *ripe*
    # blocks and seeds the next window's block, instead of gluing itself to a
    # half-grown neighbour and dragging it shut at width 3 (the chain
    # pathology: 7.5 records/depth on randcirc at n=34 where block tiling
    # needs ~4.75).
    i, nops = 0, len(ops)
    while i < nops:
        if not (reorder and op_diag[i]):
            place(i)
            i += 1
            continue
        j = i
        while j < nops and op_diag[j]:
            j += 1
        pending = list(range(i, j))
        while pending:
            pick = next((k for k in pending if fits_whole(k)), pending[0])
            pending.remove(pick)
            place(pick)
        i = j

    live = [c for c in clusters if c.merged_into is None]
    live.sort(key=lambda c: c.emit_seq)
    return live


def fuse(ops, nqubits, max_qubits, dtype=None, commute=None, reorder=None,
         peephole=None):
    """Fuse a lowered op list into a shorter list of the same record shape.

    ``ops`` is the list of ``(matrix, targets, controls, control_values)``
    records ``bluesv.cirqsim.CirqRunner.compile`` produces: ``matrix`` a flat
    row-major ``4^len(targets)`` buffer, ``targets[0]`` the least significant
    matrix index bit, ``controls``/``control_values`` the peeled controls.

    Ops are greedily grouped into dense unitaries over at most ``max_qubits``
    qubits (plan sections 3.4, 3.4c) and composed in the bluesv convention
    (section 3.5).  Fused records have empty ``controls``/``values``; a controlled
    op joins its cluster as a dense unitary over ``targets + controls`` when that
    fits the cap, and otherwise stays standalone with its peeled controls intact
    and acts as a barrier on all its qubits (section 3.6).

    ``max_qubits`` of ``0`` or ``None`` disables fusion and returns the input
    lowering exactly (same record objects, in the same order) -- the
    bit-for-bit escape hatch of criterion F-C4.

    ``commute`` selects the commutation relation used while clustering; ``None``
    (the default) reads ``BLUESV_COMMUTE``, ``False`` restores the F2
    order-preserving walk.

    ``reorder`` enables the diagonal-run reorder (M5d): within a maximal run
    of consecutive diagonal records, pure-merge ops are placed first so
    brickwork CZ moments build cap-wide blocks instead of width-3 chains.
    ``None`` (the default) reads ``BLUESV_DIAG_REORDER`` (on unless set to 0);
    it is a no-op under ``commute=False``.

    ``peephole`` first composes runs of adjacent ops on the same
    ``<= min(2, max_qubits)`` qubits as far as they compose to a diagonal
    matrix (:func:`bluesv.fusion.peephole.peephole`), so a CNOT.Rz.CNOT
    reaches the planner as one diagonal record.  ``None``
    (the default) reads ``BLUESV_PEEPHOLE`` (on unless set to 0).

    ``dtype`` is the matrix dtype of the emitted records; ``None`` (the default)
    means "whatever the input records use", so a caller that already lowered at
    its run precision gets the same precision back.  Composition itself is
    always complex128 and the cast happens once, here at emit.
    """
    ops = list(ops)
    if not max_qubits or not ops:
        return ops
    max_qubits = int(max_qubits)
    if dtype is None:
        dtype = np.asarray(ops[0][0]).dtype
    dtype = np.dtype(dtype)
    if peephole is None:
        peephole = _peephole_default()
    if peephole:
        from .peephole import peephole as _peephole  # it imports this module
        ops = _peephole(ops, min(2, max_qubits))

    fused = []
    for cluster in plan_clusters(ops, nqubits, max_qubits, commute=commute,
                                 reorder=reorder):
        if len(cluster.members) == 1:
            # nothing to compose: re-emit the original record, which also keeps
            # the peeled-control fast path for ops that never fused
            record = ops[cluster.members[0]]
            if np.asarray(record[0]).dtype == dtype:
                fused.append(record)
            else:
                fused.append((np.ascontiguousarray(record[0], dtype=dtype),
                              record[1], record[2], record[3]))
            continue

        members = []
        for i in cluster.members:
            matrix, targets, controls, values = ops[i]
            if controls:
                u, qubits = dense_from_controlled(matrix, targets, controls,
                                                  values)
            else:
                u, qubits = matrix, list(targets)
            members.append((u, qubits))

        targets = sorted(cluster.qubits)
        u = compose_cluster(members, targets)
        fused.append((np.ascontiguousarray(u, dtype=dtype).reshape(-1),
                      targets, [], []))
    return fused
