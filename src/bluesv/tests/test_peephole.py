"""Host-only tests for the same-pair peephole (:mod:`bluesv.fusion.peephole`)
and its place at the head of :func:`bluesv.fusion.fuse`.

Unlike ``test_fusion.py`` this file needs neither cupy nor the CPU extension:
the lowering is :func:`bluesv.lower.lower_circuit` itself and the records are
replayed with :mod:`bluesv.ref`, so it runs on any box with Cirq.
"""

from __future__ import annotations

import numpy as np
import pytest

from bluesv import ref
from bluesv.ref.enums import ComputeType, MatrixLayout

cirq = pytest.importorskip("cirq")

from bluesv.fusion import fuse, peephole  # noqa: E402
from bluesv.fusion.cluster import _is_diagonal, _peephole_default  # noqa: E402
from bluesv.lower import lower_circuit  # noqa: E402

from .conftest import random_unitary, rng_for  # noqa: E402

DT = np.complex128


def _raw(circuit, nqubits):
    return lower_circuit(circuit, nqubits, DT, 0)[0]


def _apply(ops, sv, nqubits):
    for matrix, targets, controls, values in ops:
        ref.apply_matrix(sv, nqubits, np.asarray(matrix, dtype=DT),
                         MatrixLayout.ROW, 0, targets, controls, values,
                         ComputeType.COMPUTE_64F)
    return sv


def _total_unitary(ops, nqubits):
    dim = 1 << nqubits
    u = np.zeros((dim, dim), dtype=DT)
    for col in range(dim):
        sv = np.zeros(dim, dtype=DT)
        sv[col] = 1.0
        u[:, col] = _apply(ops, sv, nqubits)
    return u


def _cirq_unitary(circuit, nqubits):
    # descending order makes qubit 0 the least significant index bit, as in bluesv
    return circuit.unitary(qubit_order=list(reversed(cirq.LineQubit.range(nqubits))))


def _mixed_circuit(nqubits, ngates, seed):
    """Dense and diagonal 1q/2q gates, controlled ops (control value 0 or 1)
    and 3q gates, the last two wider than the peephole at one control."""
    rng = rng_for("peephole", nqubits, ngates, seed)
    qs = cirq.LineQubit.range(nqubits)
    ops = []
    for _ in range(ngates):
        kind = int(rng.integers(0, 8))
        a, b, c = (qs[int(q)] for q in rng.permutation(nqubits)[:3])
        if kind == 0:
            ops.append(cirq.rz(float(rng.uniform(-np.pi, np.pi)))(a))
        elif kind == 1:
            ops.append(rng.choice([cirq.H, cirq.X, cirq.S, cirq.T])(a))
        elif kind == 2:
            ops.append(cirq.CZPowGate(exponent=float(rng.uniform(-1, 1)))(a, b))
        elif kind == 3:
            ops.append(rng.choice([cirq.CNOT, cirq.SWAP])(a, b))
        elif kind == 4:
            ops.append(cirq.MatrixGate(random_unitary(rng, 4, DT))(a, b))
        elif kind == 5:
            ops.append(cirq.MatrixGate(random_unitary(rng, 2, DT))(a).controlled_by(
                b, control_values=[int(rng.integers(0, 2))]))
        elif kind == 6:
            ops.append(cirq.MatrixGate(random_unitary(rng, 2, DT))(a).controlled_by(
                b, c, control_values=[int(v) for v in rng.integers(0, 2, size=2)]))
        else:
            ops += [cirq.CNOT(a, b), cirq.rz(float(rng.uniform(-np.pi, np.pi)))(b),
                    cirq.CNOT(a, b)]
    return cirq.Circuit(ops)


def _qaoa_complete(nqubits, seed):
    """The suite's qaoa shape: H layer, CNOT.Rz.CNOT per edge of K_n, rx layer."""
    rng = rng_for("peephole-qaoa", nqubits, seed)
    qs = cirq.LineQubit.range(nqubits)
    ops = [cirq.H(q) for q in qs]
    for i in range(nqubits):
        for j in range(i + 1, nqubits):
            ops += [cirq.CNOT(qs[i], qs[j]),
                    cirq.rz(float(rng.uniform(-np.pi, np.pi)))(qs[j]),
                    cirq.CNOT(qs[i], qs[j])]
    ops += [cirq.rx(float(rng.uniform(-np.pi, np.pi)))(q) for q in qs]
    return cirq.Circuit(ops)


def test_cnot_rz_cnot_becomes_one_diagonal_record():
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit([cirq.CNOT(*qs), cirq.rz(0.7)(qs[1]), cirq.CNOT(*qs)])
    raw = _raw(circuit, 2)
    assert [_is_diagonal(m) for m, *_ in raw] == [False, True, False]
    (rec,) = peephole(raw)
    assert rec[1:] == ([0, 1], [], [])
    assert _is_diagonal(rec[0])
    np.testing.assert_allclose(np.asarray(rec[0]).reshape(4, 4),
                               _cirq_unitary(circuit, 2), atol=1e-12)


@pytest.mark.parametrize("width", [1, 2, 3])
@pytest.mark.parametrize("seed", range(4))
def test_peephole_preserves_the_circuit_unitary(width, seed):
    nqubits = 5
    circuit = _mixed_circuit(nqubits, 40, seed)
    raw = _raw(circuit, nqubits)
    out = peephole(raw, width)
    for rec in out:
        # only input records (passed through) may be wider than the peephole
        assert len(rec[1]) + len(rec[2]) <= width or any(rec is r for r in raw)
    np.testing.assert_allclose(_total_unitary(out, nqubits),
                               _cirq_unitary(circuit, nqubits), atol=1e-10)


def test_lone_records_pass_through_unchanged():
    """A group of one is the input record object, peeled controls and all."""
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([
        cirq.X(qs[0]).controlled_by(qs[1], control_values=[0]),
        cirq.H(qs[2]),
        cirq.CCZ(*qs),
    ])
    raw = _raw(circuit, 3)
    out = peephole(raw, 2)
    assert len(out) == len(raw)
    assert all(o is r for o, r in zip(out, raw))


def test_only_ops_adjacent_on_all_their_qubits_compose():
    """An op that would have to move past another op on one of its qubits stays
    put: here the CZ(0, 1) follows separate groups on qubit 0 and qubit 1, and
    the wide CCZ is a barrier between Z(2) and T(2).  Every gate is diagonal,
    so any group the walk wrongly formed would compose."""
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit([
        cirq.T(qs[0]), cirq.S(qs[1]), cirq.CZ(qs[0], qs[1]),
        cirq.Z(qs[2]), cirq.CCZ(*qs), cirq.T(qs[2]),
    ])
    raw = _raw(circuit, 3)
    out = peephole(raw, 2)
    # the CZ sees two latest groups and the T(2) sees the CCZ, which is too
    # wide to join: nothing composes
    assert all(o is r for o, r in zip(out, raw)) and len(out) == len(raw)
    # an untouched qubit does not stop the CZ joining X(0)'s group, and the
    # three conjugate to a diagonal
    circuit = cirq.Circuit([cirq.X(qs[0]), cirq.CZ(qs[0], qs[1]), cirq.X(qs[0])])
    (rec,) = peephole(_raw(circuit, 3), 2)
    assert rec[1] == [0, 1]
    assert _is_diagonal(rec[0])


def test_dense_runs_stay_as_they_were():
    """A run whose product is dense is re-emitted record for record, in input
    order -- here H.CZ.H, a CNOT -- even with other ops interleaved."""
    qs = cirq.LineQubit.range(3)
    circuit = cirq.Circuit(cirq.Moment([op]) for op in [
        cirq.H(qs[0]), cirq.T(qs[2]), cirq.CZ(qs[0], qs[1]), cirq.H(qs[2]),
        cirq.H(qs[1]),
    ])
    raw = _raw(circuit, 3)
    out = peephole(raw, 2)
    assert len(out) == len(raw)
    assert all(o is r for o, r in zip(out, raw))


def test_only_the_leading_generalized_permutations_compose():
    """CZ.H.H is diagonal, but only the CZ comes before a dense op, so the run
    is left as it was; a CNOT.Rz.CNOT before a dense Rx composes."""
    qs = cirq.LineQubit.range(2)
    circuit = cirq.Circuit(cirq.Moment([op]) for op in [
        cirq.CZ(*qs), cirq.H(qs[0]), cirq.H(qs[0])])
    raw = _raw(circuit, 2)
    out = peephole(raw)
    assert len(out) == len(raw) and all(o is r for o, r in zip(out, raw))
    circuit = cirq.Circuit(cirq.Moment([op]) for op in [
        cirq.CNOT(*qs), cirq.rz(0.7)(qs[1]), cirq.CNOT(*qs), cirq.rx(0.3)(qs[0])])
    raw = _raw(circuit, 2)
    out = peephole(raw)
    assert len(out) == 2 and out[0][1:] == ([0, 1], [], []) and out[1] is raw[3]
    assert _is_diagonal(out[0][0])


def test_only_the_diagonal_prefix_of_a_run_composes():
    """CNOT.Rz.CNOT followed by Rx on both qubits (a qaoa cost edge taking in
    the mixer): the three compose, the Rx stay where they were."""
    qs = cirq.LineQubit.range(3)
    # one moment per op, so the lowering keeps this order
    circuit = cirq.Circuit(cirq.Moment([op]) for op in [
        cirq.CNOT(qs[0], qs[1]), cirq.H(qs[2]), cirq.rz(0.7)(qs[1]),
        cirq.CNOT(qs[0], qs[1]), cirq.rx(0.3)(qs[0]), cirq.T(qs[2]),
        cirq.rx(0.4)(qs[1]),
    ])
    raw = _raw(circuit, 3)
    out = peephole(raw, 2)
    assert len(out) == len(raw) - 2
    assert out[0][1:] == ([0, 1], [], []) and _is_diagonal(out[0][0])
    # the rest are the input records, in input order
    assert all(o is r for o, r in zip(out[1:], [raw[1], raw[4], raw[5], raw[6]]))
    np.testing.assert_allclose(_total_unitary(out, 3), _cirq_unitary(circuit, 3),
                               atol=1e-12)
    # a prefix on fewer qubits than its group stays that narrow
    circuit = cirq.Circuit(cirq.Moment([op]) for op in [
        cirq.rz(0.3)(qs[0]), cirq.T(qs[0]), cirq.CNOT(qs[0], qs[1])])
    raw = _raw(circuit, 3)
    out = peephole(raw, 2)
    assert len(out) == 2 and out[0][1:] == ([0], [], []) and out[1] is raw[2]
    np.testing.assert_allclose(_total_unitary(out, 3), _cirq_unitary(circuit, 3),
                               atol=1e-12)


def test_lowering_runs_the_peephole_only_with_fusion(monkeypatch):
    nqubits = 6
    circuit = _qaoa_complete(nqubits, 0)
    raw = lower_circuit(circuit, nqubits, np.complex64, 0)[0]
    monkeypatch.delenv("BLUESV_PEEPHOLE", raising=False)
    # cap 0 is still exactly one record per Cirq operation
    assert len(raw) == len(list(circuit.all_operations()))
    on = lower_circuit(circuit, nqubits, np.complex64, 4)[0]
    off = lower_circuit(circuit, nqubits, np.complex64, 4, peephole=False)[0]
    # the peephole lives in fuse(), so fusing the raw lowering by hand gives
    # what the runners get, with or without it
    for got, peep in ((on, True), (off, False)):
        want = fuse(raw, nqubits, 4, dtype=np.complex64, peephole=peep)
        assert len(got) == len(want)
        for (m, t, c, v), (wm, wt, wc, wv) in zip(got, want):
            np.testing.assert_array_equal(m, wm)
            assert (t, c, v) == (wt, wc, wv)
    monkeypatch.setenv("BLUESV_PEEPHOLE", "0")
    assert len(lower_circuit(circuit, nqubits, np.complex64, 4)[0]) == len(off)
    assert len(on) < len(off)
    assert all(np.asarray(m).dtype == np.complex64 for m, *_ in on)


@pytest.mark.parametrize("cap", [3, 4])
def test_zz_layer_fuses_to_diagonal_records_only_with_the_peephole(cap):
    """The cost layer alone: every CNOT.Rz.CNOT composes to a diagonal pair,
    so with the peephole every fused record is diagonal; without it the
    planner sees the CNOTs as dense and emits dense records.  (At cap 2 the
    planner already clusters each triple on its own, so there is no gap.)"""
    nqubits = 6
    circuit = cirq.Circuit(op for op in _qaoa_complete(nqubits, 2).all_operations()
                           if not isinstance(op.gate, (cirq.HPowGate, cirq.Rx)))
    on = lower_circuit(circuit, nqubits, DT, cap, peephole=True)[0]
    off = lower_circuit(circuit, nqubits, DT, cap, peephole=False)[0]
    assert all(_is_diagonal(m) for m, *_ in on)
    assert not all(_is_diagonal(m) for m, *_ in off)
    assert len(on) < len(off)
    np.testing.assert_allclose(_total_unitary(on, nqubits),
                               _cirq_unitary(circuit, nqubits), atol=1e-10)


@pytest.mark.parametrize("cap", [2, 3, 4])
def test_qaoa_fuses_to_fewer_records(cap):
    nqubits = 8
    circuit = _qaoa_complete(nqubits, 1)
    on = lower_circuit(circuit, nqubits, DT, cap, peephole=True)[0]
    off = lower_circuit(circuit, nqubits, DT, cap, peephole=False)[0]
    assert len(on) < len(off)
    np.testing.assert_allclose(_total_unitary(on, nqubits),
                               _cirq_unitary(circuit, nqubits), atol=1e-10)


def _brickwork(nqubits, depth, seed):
    """The blog's random circuit shape: per depth unit a random 1q unitary on
    every qubit, then a CZ brickwork starting at qubit ``depth % 2``."""
    rng = rng_for("peephole-brickwork", nqubits, depth, seed)
    qs = cirq.LineQubit.range(nqubits)
    moments = []
    for d in range(depth):
        moments.append(cirq.Moment(cirq.MatrixGate(random_unitary(rng, 2, DT))(q)
                                   for q in qs))
        moments.append(cirq.Moment(cirq.CZ(qs[i], qs[i + 1])
                                   for i in range(d % 2, nqubits - 1, 2)))
    return cirq.Circuit(moments)


@pytest.mark.parametrize("cap", [2, 3, 4])
def test_brickwork_gets_no_more_records_with_the_peephole(cap):
    """Each CZ starts a group that takes in the next layer's 1q gates; composed
    whole, those groups were dense 2q blocks the planner could not reorder
    (cap 4, n = 30, depth 100: 357 records off, 650 on before the diagonal
    test).  None of them is diagonal, so the planner sees the raw ops."""
    nqubits = 8
    circuit = _brickwork(nqubits, 10, 0)
    on = lower_circuit(circuit, nqubits, DT, cap, peephole=True)[0]
    off = lower_circuit(circuit, nqubits, DT, cap, peephole=False)[0]
    assert len(on) <= len(off)
    np.testing.assert_allclose(_total_unitary(on, nqubits),
                               _cirq_unitary(circuit, nqubits), atol=1e-10)


@pytest.mark.parametrize("cap", [2, 3, 4])
@pytest.mark.parametrize("seed", range(3))
def test_lowering_with_peephole_preserves_the_circuit_unitary(cap, seed):
    nqubits = 6
    circuit = _mixed_circuit(nqubits, 50, seed)
    ops = lower_circuit(circuit, nqubits, DT, cap, peephole=True)[0]
    np.testing.assert_allclose(_total_unitary(ops, nqubits),
                               _cirq_unitary(circuit, nqubits), atol=1e-10)


@pytest.mark.parametrize("value,want", [
    ("", True), ("1", True), ("TRUE", True), ("on", True),
    ("0", False), ("False", False), ("no", False), (" off ", False),
])
def test_env_flag_spellings(value, want, monkeypatch):
    monkeypatch.setenv("BLUESV_PEEPHOLE", value)
    assert _peephole_default() is want


def test_env_flag_rejects_anything_else(monkeypatch):
    monkeypatch.setenv("BLUESV_PEEPHOLE", "maybe")
    with pytest.raises(ValueError, match="BLUESV_PEEPHOLE"):
        _peephole_default()
