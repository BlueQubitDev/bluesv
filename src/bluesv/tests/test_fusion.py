"""Host-only tests for :mod:`bluesv.fusion` -- tests 1-3 of the fusion plan.

``docs/decisions/0002-cirq-gate-fusion.md`` section 4 asks for three GPU-free gates on the
fusion pass, and this file is all three:

1. **composition** -- the fused matrix of a hand-picked cluster equals
   ``cirq.Circuit(...).unitary()`` with the qubit reversal applied, which pins
   the bluesv endianness convention (``targets[0]`` = least significant matrix
   index bit) independently of the GPU;
2. **clustering invariants** -- on seeded random circuits (a uniform mix, the
   merge-heavy qaoa shape and the commutation-heavy diagmix shape, see
   :data:`SHAPES`): the emitted list orders every shared-qubit pair the way the
   input did unless both records are diagonal (section 3.4c), no fused cluster
   exceeds the cap, open clusters coexist (dense sets pairwise disjoint and
   unreachable from any other open cluster), ``commute=False`` restores the
   stricter F2 walk, and ``max_qubits=0`` reproduces the lowering exactly;
3. **differential oracle** -- our fuser and ``cirq.merge_k_qubit_unitaries``, an
   independent verified fuser, must both preserve the circuit unitary.

Nothing here touches the GPU: the lowering is driven through
``CirqRunner.compile`` with a stand-in ``self`` (see :func:`_lower`) and the
fused records are replayed with :mod:`bluesv.ref`, which doubles as a check that
what we emit is a *legal* cuStateVec ``apply_matrix`` call.
"""

from __future__ import annotations

import types

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import ComputeType, MatrixLayout

cirq = pytest.importorskip("cirq")
pytest.importorskip("cupy")  # bluesv.cirqsim imports it at module scope

from bluesv.cirqsim import DTYPES, CirqRunner  # noqa: E402
from bluesv.fusion import compose_cluster, fuse, plan_clusters  # noqa: E402
from bluesv.fusion.cluster import _MAX_OPEN, _is_diagonal  # noqa: E402

from .conftest import random_unitary, rng_for  # noqa: E402


# ------------------------------------------------------------------ helpers

def _lower(circuit, nqubits, precision="double"):
    """The *real* ``cirqsim`` lowering, without allocating a state vector.

    ``CirqRunner.compile`` only reads ``self.dtype``/``self.nqubits``/
    ``self.fusion_max_qubits`` and writes ``self.ops``/``self.measured``, so
    calling it on a stand-in object gives the exact records ``compile`` feeds to
    :func:`bluesv.fusion.fuse` -- no handle, no device memory, no kernel
    compilation.  The stub disables the runner's own fusion so that this file
    always starts from the raw one-op-one-record lowering.
    """
    stub = types.SimpleNamespace(dtype=DTYPES[precision][0], nqubits=nqubits,
                                 fusion_max_qubits=0, ops=[], measured=[])
    return CirqRunner.compile(stub, circuit)


def _reversed_order(nqubits):
    """Cirq qubit order whose unitary uses bluesv's index-bit convention.

    ``cirq.unitary`` makes the *first* qubit of the order the most significant
    matrix index bit, so handing it the line qubits in descending order yields a
    matrix indexed exactly like bluesv's (qubit 0 = LSB).
    """
    return list(reversed(cirq.LineQubit.range(nqubits)))


def _cirq_unitary(circuit, nqubits):
    return circuit.unitary(qubit_order=_reversed_order(nqubits))


def _apply(ops, sv, nqubits):
    """Replay lowered records onto ``sv`` with the reference model."""
    for matrix, targets, controls, values in ops:
        ref.apply_matrix(sv, nqubits, matrix, MatrixLayout.ROW, 0, targets,
                         controls, values, ComputeType.COMPUTE_64F)
    return sv


def _total_unitary(ops, nqubits):
    """The unitary a lowered op list implements, column by column."""
    dim = 1 << nqubits
    u = np.zeros((dim, dim), dtype=np.complex128)
    for col in range(dim):
        sv = np.zeros(dim, dtype=np.complex128)
        sv[col] = 1.0
        u[:, col] = _apply(ops, sv, nqubits)
    return u


def _random_circuit(nqubits, ngates, seed):
    """A seeded circuit mixing 1q/2q/3q gates and controlled ``MatrixGate``s.

    The 2-control case exists to reach the plan-section-3.6 standalone path: at
    ``max_qubits`` 2 (and even 3) such an op is too wide to fuse and must keep
    its peeled controls.
    """
    rng = rng_for("fusion", nqubits, ngates, seed)
    qs = cirq.LineQubit.range(nqubits)
    ops = []
    for _ in range(ngates):
        kind = int(rng.integers(0, 6))
        pick = rng.permutation(nqubits)
        if kind == 0:
            ops.append(rng.choice([cirq.H, cirq.X, cirq.T, cirq.S])(qs[pick[0]]))
        elif kind == 1:
            ops.append(cirq.rz(float(rng.uniform(-np.pi, np.pi)))(qs[pick[0]]))
        elif kind == 2:
            ops.append(cirq.MatrixGate(random_unitary(rng, 2, np.complex128))(
                qs[pick[0]]))
        elif kind == 3:
            ops.append(rng.choice([cirq.CNOT, cirq.CZ, cirq.SWAP])(
                qs[pick[0]], qs[pick[1]]))
        elif kind == 4:
            ops.append(cirq.MatrixGate(random_unitary(rng, 8, np.complex128))(
                qs[pick[0]], qs[pick[1]], qs[pick[2]]))
        else:
            ncontrols = 1 + int(rng.integers(0, 2))
            controls = [qs[q] for q in pick[2:2 + ncontrols]]
            values = [int(v) for v in rng.integers(0, 2, size=ncontrols)]
            ops.append(cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(
                qs[pick[0]], qs[pick[1]]).controlled_by(*controls,
                                                       control_values=values))
    return cirq.Circuit(ops)


def _qaoa_circuit(nqubits, ngates, seed):
    """A qaoa-shaped circuit: H layer, then ZZ ring layers, then an rx layer.

    This is the shape that defeated the pre-merge clustering (plan section
    3.4b): the leading ``H`` layer opens one single-qubit cluster *per qubit*, so
    every following 2q gate sees two open clusters at once and rule 3 used to
    close both instead of merging them.  ``ngates`` is a budget, converted to a
    whole number of ``p`` layers.
    """
    rng = rng_for("fusion-qaoa", nqubits, ngates, seed)
    qs = cirq.LineQubit.range(nqubits)
    ops = [cirq.H(q) for q in qs]
    layers = max(1, ngates // (4 * nqubits))
    for _ in range(layers):
        for a in range(nqubits):
            b = (a + 1) % nqubits
            ops += [cirq.CNOT(qs[a], qs[b]),
                    cirq.rz(float(rng.uniform(-np.pi, np.pi)))(qs[b]),
                    cirq.CNOT(qs[a], qs[b])]
        ops += [cirq.rx(float(rng.uniform(-np.pi, np.pi)))(q) for q in qs]
    return cirq.Circuit(ops)


def _diagmix_circuit(nqubits, ngates, seed):
    """A seeded mix of diagonal and dense gates -- the F3 shape (plan 3.4c).

    Roughly half the ops lower to *diagonal* matrices (rz, Z/S/T, ``CZPowGate``,
    a peeled controlled-Z), so open clusters coexist on shared qubits and the
    emitted order stops being a topological order of the input; the rest are
    dense (H/X, CNOT/SWAP, a random 2q ``MatrixGate``) and act as walls.  This is
    the shape that reaches every branch of the section-3.4c walk, and running it
    through :func:`test_fusion_preserves_the_circuit_unitary` is what pins
    commutation against the Cirq oracle.
    """
    rng = rng_for("fusion-diagmix", nqubits, ngates, seed)
    qs = cirq.LineQubit.range(nqubits)
    ops = []
    for _ in range(ngates):
        kind = int(rng.integers(0, 7))
        pick = rng.permutation(nqubits)
        if kind == 0:
            ops.append(cirq.rz(float(rng.uniform(-np.pi, np.pi)))(qs[pick[0]]))
        elif kind == 1:
            ops.append(rng.choice([cirq.Z, cirq.S, cirq.T])(qs[pick[0]]))
        elif kind == 2:
            ops.append(cirq.CZPowGate(exponent=float(rng.uniform(-1, 1)))(
                qs[pick[0]], qs[pick[1]]))
        elif kind == 3:
            # peeled controls preserve diagonality: a 2x2 diagonal target matrix
            # with one control is still diagonal on both of its qubits
            ops.append(cirq.Z(qs[pick[0]]).controlled_by(qs[pick[1]]))
        elif kind == 4:
            ops.append(rng.choice([cirq.H, cirq.X])(qs[pick[0]]))
        elif kind == 5:
            ops.append(rng.choice([cirq.CNOT, cirq.SWAP])(qs[pick[0]], qs[pick[1]]))
        else:
            ops.append(cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(
                qs[pick[0]], qs[pick[1]]))
    return cirq.Circuit(ops)


def _qft_circuit(nqubits):
    """The suite's qft shape: H, a CZPow ladder per qubit, then a SWAP layer.

    Copied from ``test_cirqsim.py``'s ``_qft`` -- the workload F3 exists for, and
    the one the ``docs/RESULTS_benchmarks_gpu.md`` F-C2 row is measured on (220 raw ops at
    20 qubits).
    """
    qs = cirq.LineQubit.range(nqubits)
    circuit = cirq.Circuit()
    for i in range(nqubits):
        circuit.append(cirq.H(qs[i]))
        for j in range(i + 1, nqubits):
            circuit.append(cirq.CZPowGate(exponent=1 / 2 ** (j - i)).on(
                qs[j], qs[i]))
    for i in range(nqubits // 2):
        circuit.append(cirq.SWAP(qs[i], qs[nqubits - i - 1]))
    return circuit


#: Randomized shapes every clustering grid runs over: a uniform-ish mix, the
#: merge-heavy qaoa shape of :func:`_qaoa_circuit`, and the commutation-heavy
#: diagonal/dense mix of :func:`_diagmix_circuit`.
SHAPES = {"random": _random_circuit, "qaoa": _qaoa_circuit,
          "diagmix": _diagmix_circuit}


# ------------------------------------------------------- 1. composition

def _cluster_1q_chain(qs):
    return cirq.Circuit([cirq.H(qs[0]), cirq.rx(0.3)(qs[0]), cirq.Z(qs[0]),
                         cirq.S(qs[0])])


def _cluster_1q_plus_cnot(qs):
    return cirq.Circuit([cirq.H(qs[0]), cirq.CNOT(qs[0], qs[1]),
                         cirq.rx(0.7)(qs[1])])


def _cluster_two_2q(qs):
    rng = np.random.default_rng(11)
    return cirq.Circuit([
        cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(qs[0], qs[1]),
        cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(qs[1], qs[2]),
    ])


def _cluster_controlled(qs):
    """A controlled ``MatrixGate`` fusing as a dense unitary (plan 3.6)."""
    rng = np.random.default_rng(12)
    return cirq.Circuit([
        cirq.H(qs[0]),
        cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(
            qs[0], qs[1]).controlled_by(qs[2], control_values=[0]),
        cirq.rz(0.9)(qs[2]),
    ])


@pytest.mark.parametrize("build,nqubits", [
    (_cluster_1q_chain, 1),
    (_cluster_1q_plus_cnot, 2),
    (_cluster_two_2q, 3),
    (_cluster_controlled, 3),
], ids=["1q_chain", "1q_plus_cnot", "two_overlapping_2q", "controlled"])
def test_fused_matrix_equals_the_cirq_unitary(build, nqubits):
    """One cluster, one record, and its matrix is Cirq's unitary reversed."""
    circuit = build(cirq.LineQubit.range(nqubits))
    ops = _lower(circuit, nqubits)
    fused = fuse(ops, nqubits, 4)

    assert len(fused) == 1
    matrix, targets, controls, values = fused[0]
    assert targets == list(range(nqubits))
    assert list(controls) == [] and list(values) == []
    assert matrix.dtype == np.dtype(np.complex128)
    assert matrix.shape == (1 << (2 * nqubits),)

    got = matrix.reshape(1 << nqubits, 1 << nqubits)
    np.testing.assert_allclose(got, _cirq_unitary(circuit, nqubits), atol=1e-12)


def test_compose_cluster_applies_members_in_order():
    """``compose_cluster`` composes left to right: [A, B] means B @ A."""
    rng = np.random.default_rng(5)
    a = random_unitary(rng, 2, np.complex128)
    b = random_unitary(rng, 2, np.complex128)
    got = compose_cluster([(a, [3]), (b, [3])], [3])
    np.testing.assert_allclose(got, b @ a, atol=1e-14)


def test_compose_cluster_places_qubits_by_position_not_by_kron():
    """A 1q gate on the cluster's *high* qubit lands in the high index bit."""
    rng = np.random.default_rng(6)
    g = random_unitary(rng, 2, np.complex128)
    got = compose_cluster([(g, [7])], [2, 7])
    np.testing.assert_allclose(got, np.kron(g, np.eye(2)), atol=1e-14)
    got_low = compose_cluster([(g, [2])], [2, 7])
    np.testing.assert_allclose(got_low, np.kron(np.eye(2), g), atol=1e-14)


# ------------------------------------------- 2. clustering invariants

CAPS = [2, 3, 4]
SEEDS = [0, 1, 2]


def _diagonal_flags(ops, cap):
    """Per-op diagonality, exactly as the walk classifies it (section 3.4c).

    An op too wide to fuse is never classified -- it is a standalone barrier that
    closes every cluster it touches -- so it counts as dense here too.
    """
    return [len(t) + len(c) <= cap and _is_diagonal(m) for m, t, c, _ in ops]


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("nqubits", [4, 6, 10])
@pytest.mark.parametrize("cap", CAPS)
@pytest.mark.parametrize("seed", SEEDS)
def test_clustering_only_inverts_commuting_pairs(shape, nqubits, cap, seed):
    """The section-3.4c order invariant, which replaces strict topological order.

    Two input ops sharing a qubit keep their relative order **unless both are
    diagonal**, in which case they commute and the swap is free.  The pre-F3 walk
    (``commute=False``, pinned by
    :func:`test_commute_off_restores_the_order_preserving_walk`) allows no
    inversion at all.
    """
    circuit = SHAPES[shape](nqubits, 40, seed)
    ops = _lower(circuit, nqubits)
    clusters = plan_clusters(ops, nqubits, cap)

    members = [i for c in clusters for i in c.members]
    assert sorted(members) == list(range(len(ops))), "every op in exactly one cluster"
    # Emission order is processing order (Cluster.emit_seq), which the
    # diagonal-run reorder may decouple from input positions -- emit_at is no
    # longer globally sorted.  The shared-qubit loop below is the semantic
    # order invariant; here just pin that emit_seq is what plan sorted by.
    assert [c.emit_seq for c in clusters] == sorted(c.emit_seq for c in clusters)

    where = {}
    for position, cluster in enumerate(clusters):
        for i in cluster.members:
            where[i] = position
    diagonal = _diagonal_flags(ops, cap)
    qubits = [set(t) | set(c) for _, t, c, _ in ops]
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            if qubits[i] & qubits[j] and where[i] > where[j]:
                assert diagonal[i] and diagonal[j], (
                    f"ops {i} and {j} share a qubit, are emitted out of order, "
                    "and do not both commute")


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("nqubits", [4, 6, 10])
@pytest.mark.parametrize("cap", CAPS)
@pytest.mark.parametrize("seed", SEEDS)
def test_no_cluster_exceeds_the_cap(shape, nqubits, cap, seed):
    """Fused records stay within the cap; wider ops stay standalone (3.6)."""
    circuit = SHAPES[shape](nqubits, 40, seed)
    ops = _lower(circuit, nqubits)
    clusters = plan_clusters(ops, nqubits, cap)
    # the clusters are of the raw records, so pair them with fuse() minus the
    # same-pair peephole, which would change its input first
    fused = fuse(ops, nqubits, cap, peephole=False)
    assert len(fused) == len(clusters)

    for cluster, record in zip(clusters, fused):
        matrix, targets, controls, values = record
        if len(cluster.members) == 1:
            # emitted verbatim: an op too wide to fuse keeps its peeled controls
            assert record is ops[cluster.members[0]]
            continue
        assert len(cluster.qubits) <= cap
        assert targets == sorted(cluster.qubits)
        assert list(controls) == [] and list(values) == []
        assert matrix.size == 1 << (2 * len(targets))
        assert matrix.dtype == np.dtype(np.complex128)
        assert matrix.flags["C_CONTIGUOUS"]


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("nqubits", [4, 6, 10])
@pytest.mark.parametrize("cap", CAPS)
@pytest.mark.parametrize("seed", SEEDS)
def test_open_clusters_coexist(shape, nqubits, cap, seed):
    """The section-3.4c coexistence invariant, swept in full after every op.

    ``plan_clusters`` only checks it by size (two O(#open + nqubits) asserts per
    op); here the whole thing is walked: ``owner[q] is c`` for every open cluster
    ``c`` and every ``q in c.dense_qubits``, nothing else is in the map, and for
    every pair of open clusters both ``c.dense_qubits & c'.qubits`` and
    ``c.qubits & c'.dense_qubits`` are empty.  That is what makes merging
    order-safe: two open clusters share only qubits neither is dense on, so their
    members pairwise commute and the merged cluster may be emitted at the current
    op's position.
    """
    ops = _lower(SHAPES[shape](nqubits, 40, seed), nqubits)
    steps = []

    def check(i, open_clusters, owner):
        owned = {}
        for c in open_clusters:
            assert c.merged_into is None, f"op {i}: a merged cluster stayed open"
            assert c.dense_qubits <= c.qubits, f"op {i}: dense qubits off-cluster"
            for q in c.dense_qubits:
                assert q not in owned, f"op {i}: open clusters share dense qubit {q}"
                assert owner.get(q) is c, f"op {i}: dense qubit {q} unowned"
                owned[q] = c
        assert owned.keys() == owner.keys(), f"op {i}: stale ownership"
        for a, c in enumerate(open_clusters):
            for other in open_clusters[a + 1:]:
                assert not c.dense_qubits & other.qubits, (
                    f"op {i}: cluster reaches into another's dense qubits")
                assert not c.qubits & other.dense_qubits, (
                    f"op {i}: cluster reaches into another's dense qubits")
        assert len(open_clusters) <= _MAX_OPEN, f"op {i}: open-cluster bound broken"
        steps.append(len(open_clusters))

    plan_clusters(ops, nqubits, cap, on_step=check)
    assert len(steps) == len(ops)
    if shape == "qaoa":
        # the section-3.1 mechanism: the leading H layer opens one cluster per
        # qubit, so the invariant is being checked in the state merging needs
        assert max(steps) >= nqubits


def test_merging_is_what_makes_the_qaoa_shape_fuse():
    """Plan 3.4b: pre-merge this shape fused 1.07x, the F-C2 failure that
    motivated F0.5.  With merging it clears the 2.5x bar comfortably."""
    nqubits = 10
    ops = _lower(_qaoa_circuit(nqubits, 40, 0), nqubits)
    fused = fuse(ops, nqubits, 4)
    assert len(ops) >= 2.5 * len(fused)


@pytest.mark.parametrize("max_qubits", [0, None])
def test_disabled_fusion_returns_the_lowering_unchanged(max_qubits):
    """F-C4's escape hatch: same records, same order, same objects."""
    nqubits = 6
    ops = _lower(_random_circuit(nqubits, 30, 3), nqubits)
    out = fuse(ops, nqubits, max_qubits)
    assert out == ops
    assert all(a is b for a, b in zip(out, ops))


def test_emitted_dtype_follows_the_lowering():
    """Records come back in the precision they were lowered at (F1 wiring)."""
    nqubits = 5
    for precision, dtype in (("single", np.complex64), ("double", np.complex128)):
        ops = _lower(_random_circuit(nqubits, 30, 4), nqubits, precision)
        for matrix, targets, _, _ in fuse(ops, nqubits, 4):
            assert matrix.dtype == np.dtype(dtype)
            assert matrix.size == 1 << (2 * len(targets))
        # ... unless the caller asks for something else
        for matrix, _, _, _ in fuse(ops, nqubits, 4, dtype=np.complex128):
            assert matrix.dtype == np.dtype(np.complex128)


def test_wide_controlled_op_stays_standalone_and_acts_as_a_barrier():
    """Plan 3.6: too wide to fuse => peeled controls kept, clusters closed."""
    qs = cirq.LineQubit.range(3)
    rng = np.random.default_rng(8)
    circuit = cirq.Circuit([
        cirq.H(qs[0]),
        cirq.MatrixGate(random_unitary(rng, 2, np.complex128))(qs[0]).controlled_by(
            qs[1], qs[2]),
        cirq.rz(0.4)(qs[0]),
    ])
    ops = _lower(circuit, 3)
    fused = fuse(ops, 3, 2)
    assert len(fused) == 3
    assert fused[1] is ops[1]
    assert list(fused[1][2]) == [1, 2] and list(fused[1][3]) == [1, 1]


# --------------------------------------------- 3. differential oracle

@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("nqubits,ngates", [(4, 30), (6, 40)])
@pytest.mark.parametrize("seed", SEEDS)
@pytest.mark.parametrize("cap", CAPS)
def test_fusion_preserves_the_circuit_unitary(shape, nqubits, ngates, seed, cap):
    circuit = SHAPES[shape](nqubits, ngates, seed)
    ops = _lower(circuit, nqubits)
    want = _cirq_unitary(circuit, nqubits)

    got = _total_unitary(fuse(ops, nqubits, cap), nqubits)
    np.testing.assert_allclose(got, want, atol=1e-10)
    assert cirq.allclose_up_to_global_phase(got, want)


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("nqubits,ngates", [(4, 30), (6, 40)])
@pytest.mark.parametrize("seed", SEEDS)
def test_cirq_merge_k_qubit_unitaries_is_the_independent_oracle(shape, nqubits,
                                                               ngates, seed):
    """The plan's differential fuser (3.3) on the same circuits, k=2.

    Both fusers must preserve the unitary.  The plan also predicted that our
    cap-2 op count would be *at most* Cirq's; it is not -- see
    :func:`test_cirq_subset_merging_can_beat_the_greedy_walk` -- so what is
    pinned here is the direction that actually holds: both fuse, and neither
    emits more records than the raw lowering.
    """
    circuit = SHAPES[shape](nqubits, ngates, seed)
    ops = _lower(circuit, nqubits)
    want = _cirq_unitary(circuit, nqubits)

    merged = cirq.merge_k_qubit_unitaries(circuit, k=2)
    assert cirq.allclose_up_to_global_phase(_cirq_unitary(merged, nqubits), want)

    ours = fuse(ops, nqubits, 2)
    assert len(ours) < len(ops)
    assert len(list(merged.all_operations())) <= len(ops)


def test_commutation_closes_the_disjoint_slide_witness():
    """The plan-section-4.3 witness, closed by F3 (section 3.4c).

    ``CZ(0,1); CZ(1,2); H(0)`` at cap 2: ``cirq.merge_operations`` slides
    ``H(0)`` *backwards* past the disjoint ``CZ(1,2)`` and merges it into the
    first block, reaching 2 ops.  Up to F2 we emitted 3 -- a cluster is emitted at
    its last member, so ``CZ(1,2)`` had to close the ``{0,1}`` cluster it shared
    qubit 1 with.

    Commutation gets the same 2: both CZs are diagonal, so the ``{0,1}`` and
    ``{1,2}`` clusters coexist on qubit 1; ``H(0)`` then absorbs into the first,
    which now emits *after* the second.  ``CZ(1,2)`` stays a single-member
    cluster, so it is re-emitted verbatim.
    """
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([cirq.CZ(qs[0], qs[1]), cirq.CZ(qs[1], qs[2]),
                            cirq.H(qs[0])])
    ops = _lower(circuit, 3)
    # the planner's own commutation: the peephole would compose CZ(0,1).H(0)
    # before it gets to see them
    ours = fuse(ops, 3, 2, peephole=False)
    theirs = list(cirq.merge_k_qubit_unitaries(circuit, k=2).all_operations())

    assert len(ours) == 2 == len(theirs)
    assert ours[0] is ops[1], "the lone CZ(1,2) should be re-emitted verbatim"
    assert sorted(ours[1][1]) == [0, 1]
    np.testing.assert_allclose(_total_unitary(ours, 3),
                               _cirq_unitary(circuit, 3), atol=1e-12)

    # ... and the escape hatch still reproduces the F2 answer exactly
    assert len(fuse(ops, 3, 2, commute=False, peephole=False)) == 3


# ------------------------------------------------ 4. commutation (F3, 3.4c)

def test_diagonal_detection():
    """What the walk is allowed to slide past what (section 3.4c)."""
    qs = cirq.LineQubit.range(3)
    rng = np.random.default_rng(21)
    diagonal = [cirq.Z(qs[0]), cirq.S(qs[0]), cirq.T(qs[0]),
                cirq.rz(0.7)(qs[0]), cirq.CZ(qs[0], qs[1]),
                cirq.CZPowGate(exponent=0.25)(qs[0], qs[1]),
                cirq.Z(qs[0]).controlled_by(qs[1], control_values=[0])]
    dense = [cirq.H(qs[0]), cirq.X(qs[0]), cirq.rx(0.7)(qs[0]),
             cirq.CNOT(qs[0], qs[1]), cirq.SWAP(qs[0], qs[1]),
             cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(qs[0], qs[1])]

    for op in diagonal:
        matrix = _lower(cirq.Circuit([op]), 3)[0][0]
        assert _is_diagonal(matrix), f"{op} should lower diagonal"
    for op in dense:
        matrix = _lower(cirq.Circuit([op]), 3)[0][0]
        assert not _is_diagonal(matrix), f"{op} should lower dense"


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("nqubits", [4, 6, 10])
@pytest.mark.parametrize("cap", CAPS)
@pytest.mark.parametrize("seed", SEEDS)
def test_commute_off_restores_the_order_preserving_walk(shape, nqubits, cap, seed,
                                                        monkeypatch):
    """``commute=False``/``BLUESV_COMMUTE=0`` is the F2 walk, inversions and all.

    Forcing every record dense makes every touched cluster a wall and every
    ``touch[q]`` a singleton, so the walk degenerates to the section-3.4b one:
    the strict topological order comes back, and so does the pre-F3 clustering.
    """
    ops = _lower(SHAPES[shape](nqubits, 40, seed), nqubits)
    clusters = plan_clusters(ops, nqubits, cap, commute=False)

    where = {i: position for position, c in enumerate(clusters) for i in c.members}
    qubits = [set(t) | set(c) for _, t, c, _ in ops]
    for i in range(len(ops)):
        for j in range(i + 1, len(ops)):
            if qubits[i] & qubits[j]:
                assert where[i] <= where[j], (
                    f"ops {i} and {j} share a qubit but are emitted out of order")

    # the env switch is the same lever, read per call
    monkeypatch.setenv("BLUESV_COMMUTE", "0")
    assert ([c.members for c in plan_clusters(ops, nqubits, cap)]
            == [c.members for c in clusters])


def test_qft_ladder_meets_the_fusion_target():
    """F-C2 on the workload F3 exists for: qft at 20 qubits, cap 4.

    Pre-F3 this was 220 -> 91 records, 2.42x, the one criterion the fusion
    milestone left open (``docs/RESULTS_benchmarks_gpu.md``, "Fusion verdict").  The CZ
    ladder is exactly the shape commutation unlocks: consecutive ``CZPowGate``s
    pairwise share one qubit and are all diagonal, so they pile into coexisting
    clusters instead of closing each other.
    """
    nqubits = 20
    ops = _lower(_qft_circuit(nqubits), nqubits)
    assert len(ops) == 220

    fused = fuse(ops, nqubits, 4)
    assert len(ops) >= 2.5 * len(fused), (
        f"qft fused {len(ops)} -> {len(fused)}, "
        f"{len(ops) / len(fused):.2f}x, short of the 2.5x F-C2 bar")
    # ... and the gain is commutation's, not the cap's
    assert len(fused) < len(fuse(ops, nqubits, 4, commute=False))


@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize("cap", CAPS)
def test_clustering_is_deterministic(shape, cap):
    """Same input twice, same clusters -- no set iteration order, no LRU tie.

    The section-3.4c walk picks candidates out of sets (``dense_qubits & Q``) and
    evicts on ``last_touch``; both are tie-broken on ``members[0]``, and this is
    what pins that the tie-breaks are enough.
    """
    ops = _lower(SHAPES[shape](8, 60, 0), 8)
    first = [c.members for c in plan_clusters(ops, 8, cap)]
    second = [c.members for c in plan_clusters(ops, 8, cap)]
    assert first == second


# ---------------------------------------------------------------------------
# the diagonal-run reorder (M5d)
# ---------------------------------------------------------------------------

def _brickwork_records(nqubits, depth):
    """u3-on-every-qubit + brickwork CZ, as raw records (the randcirc shape)."""
    h = (np.array([[1, 1], [1, -1]], dtype=np.complex128) / np.sqrt(2)).reshape(-1)
    cz = np.diag([1, 1, 1, -1]).astype(np.complex128).reshape(-1)
    ops = []
    for d in range(depth):
        for q in range(nqubits):
            ops.append((h.copy(), [q], [], []))
        for q in range(d % 2, nqubits - 1, 2):
            ops.append((cz.copy(), [q, q + 1], [], []))
    return ops


def test_diagonal_run_reorder_tiles_brickwork():
    """The chain pathology is gone: on brickwork at cap 4 the reorder reaches
    block tiling (~n/8 records per depth unit), where the in-order walk glues
    straddling CZs to half-grown neighbours and lands at ~n/4.6."""
    n, depth = 16, 8
    ops = _brickwork_records(n, depth)
    tiled = plan_clusters(ops, n, 4, reorder=True)
    chained = plan_clusters(ops, n, 4, reorder=False)
    assert len(tiled) < len(chained)
    # n/8 per depth unit plus edge effects; fails if the tiling regresses
    assert len(tiled) <= (n / 8) * depth * 1.25


def test_diagonal_run_reorder_preserves_the_unitary():
    """Reordered clustering composes to the same circuit unitary."""
    n, depth = 5, 4
    ops = _brickwork_records(n, depth)
    want = _total_unitary(ops, n)
    got = _total_unitary(fuse(ops, n, 4, reorder=True), n)
    np.testing.assert_allclose(got, want, atol=1e-10)
