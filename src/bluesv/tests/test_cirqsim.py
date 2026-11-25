"""Cross-check the Cirq -> bluesv.gpu driver against Cirq's own simulator.

This is the endianness gate for milestone C3: it catches qubit-order and
matrix-index-order slips *before* they show up as a mysterious benchmark
failure.  The workloads are the ones the benchmark suite generates
(``cuquantum_benchmarks.benchmarks``), rebuilt here from Cirq primitives so
the test does not depend on the vendored package.

Every state-vector comparison also runs **with gate fusion on and off** (the
:func:`fusion` fixture) in **both precisions** -- test 4 of
``docs/decisions/0002-cirq-gate-fusion.md`` section 4.  Fusion rewrites the lowered record
list, so it is exactly the kind of change that would break the two conventions
this file exists to pin, and ``fusion_max_qubits=0`` is criterion F-C4's
escape hatch back to one call per Cirq operation.
"""

from __future__ import annotations

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")
pytest.importorskip("cupy")

from bluesv.cirqsim import DTYPES, CirqRunner, state_vector_to_cirq  # noqa: E402

from .conftest import random_state, random_unitary, rng_for  # noqa: E402

#: absolute tolerance against ``cirq.Simulator`` at the same precision
PRECISIONS = {"double": 1e-10, "single": 2e-5}


@pytest.fixture(params=[4, 0], ids=["fused", "unfused"])
def fusion(request):
    """``fusion_max_qubits``: the default cap, and fusion disabled."""
    return request.param


def _qft(qubits):
    n = len(qubits)
    c = cirq.Circuit()
    for i in range(n):
        c.append(cirq.H(qubits[i]))
        for j in range(i + 1, n):
            c.append(cirq.CZPowGate(exponent=1 / 2 ** (j - i)).on(
                qubits[j], qubits[i]))
    for i in range(n // 2):
        c.append(cirq.SWAP(qubits[i], qubits[n - i - 1]))
    return c


def _ghz(qubits):
    c = cirq.Circuit([cirq.H(qubits[0])])
    c.append(cirq.CNOT(qubits[i], qubits[i + 1]) for i in range(len(qubits) - 1))
    return c


def _mixed(qubits):
    """Everything the cirq frontend can emit, including a controlled MatrixGate."""
    rng = np.random.default_rng(7)
    u = np.linalg.qr(rng.normal(size=(4, 4)) + 1j * rng.normal(size=(4, 4)))[0]
    return cirq.Circuit([
        cirq.H(qubits[0]), cirq.X(qubits[3]),
        cirq.rx(0.3).on(qubits[1]), cirq.ry(-1.1).on(qubits[2]),
        cirq.rz(2.2).on(qubits[4]),
        cirq.CNOT(qubits[0], qubits[2]), cirq.CZ(qubits[1], qubits[4]),
        cirq.SWAP(qubits[2], qubits[3]),
        cirq.CZPowGate(exponent=0.37).on(qubits[4], qubits[0]),
        cirq.MatrixGate(u, name="U").on(qubits[1], qubits[3]),
        cirq.MatrixGate(u, name="U").on(qubits[0], qubits[4]).controlled_by(
            qubits[2]),
    ])


def _random_mixed(nqubits, ngates, seed):
    """1q/2q/3q gates, controlled ``MatrixGate``s, and an op too wide to fuse.

    The 3-control 2-target op spans 5 qubits, so at the default cap of 4 it can
    never be absorbed: it exercises the peeled-control standalone path *inside* a
    fused circuit, where it also has to act as a barrier (plan section 3.6).
    """
    rng = rng_for("cirqsim-random", nqubits, ngates, seed)
    qs = cirq.LineQubit.range(nqubits)
    ops = []
    for _ in range(ngates):
        pick = rng.permutation(nqubits)
        kind = int(rng.integers(0, 6))
        if kind == 0:
            ops.append(rng.choice([cirq.H, cirq.X, cirq.Y, cirq.S, cirq.T])(
                qs[pick[0]]))
        elif kind == 1:
            ops.append(rng.choice([cirq.rx, cirq.ry, cirq.rz])(
                float(rng.uniform(-np.pi, np.pi)))(qs[pick[0]]))
        elif kind == 2:
            ops.append(rng.choice([cirq.CNOT, cirq.CZ, cirq.SWAP])(
                qs[pick[0]], qs[pick[1]]))
        elif kind == 3:
            ops.append(cirq.MatrixGate(random_unitary(rng, 8, np.complex128))(
                qs[pick[0]], qs[pick[1]], qs[pick[2]]))
        elif kind == 4:
            ops.append(cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(
                qs[pick[0]], qs[pick[1]]).controlled_by(
                    qs[pick[2]], control_values=[int(rng.integers(0, 2))]))
        else:
            ops.append(cirq.MatrixGate(random_unitary(rng, 4, np.complex128))(
                qs[pick[0]], qs[pick[1]]).controlled_by(
                    *(qs[q] for q in pick[2:5]),
                    control_values=[int(v) for v in rng.integers(0, 2, size=3)]))
    return cirq.Circuit(ops)


@pytest.mark.parametrize("build", [_qft, _ghz, _mixed], ids=["qft", "ghz", "mixed"])
@pytest.mark.parametrize("nqubits", [5, 10])
@pytest.mark.parametrize("precision", list(PRECISIONS))
def test_matches_cirq_simulator(build, nqubits, precision, fusion):
    qubits = cirq.LineQubit.range(nqubits)
    circuit = build(qubits)

    runner = CirqRunner(nqubits, precision, fusion_max_qubits=fusion)
    try:
        runner.compile(circuit)
        runner.apply_all()
        ours = state_vector_to_cirq(runner.state_vector(), nqubits)
    finally:
        runner.close()

    want = cirq.Simulator(dtype=DTYPES[precision][0]).simulate(
        circuit, qubit_order=qubits).final_state_vector
    np.testing.assert_allclose(ours, np.asarray(want),
                               atol=PRECISIONS[precision])


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("precision", list(PRECISIONS))
def test_random_circuits_match_cirq_simulator(seed, precision, fusion):
    """10 qubits of mixed widths, controls, and cluster boundaries (test 4)."""
    nqubits = 10
    qubits = cirq.LineQubit.range(nqubits)
    circuit = _random_mixed(nqubits, 40, seed)

    runner = CirqRunner(nqubits, precision, fusion_max_qubits=fusion)
    try:
        ops = list(runner.compile(circuit))
        runner.apply_all()
        ours = state_vector_to_cirq(runner.state_vector(), nqubits)
    finally:
        runner.close()

    # the 5-qubit controlled op cannot fuse at cap 4, so peeled controls must
    # survive fusion (plan section 3.6)
    assert any(controls for _, _, controls, _ in ops)

    want = cirq.Simulator(dtype=DTYPES[precision][0]).simulate(
        circuit, qubit_order=qubits).final_state_vector
    np.testing.assert_allclose(ours, np.asarray(want),
                               atol=PRECISIONS[precision])


def test_the_fusion_cap_is_a_knob_on_compile():
    """F-C4: fusion shrinks the call count, and ``0`` gives back the lowering."""
    nqubits = 10
    circuit = _qft(cirq.LineQubit.range(nqubits))
    counts = {}
    for cap in (0, 2, 4):
        runner = CirqRunner(nqubits, "double", fusion_max_qubits=cap)
        try:
            counts[cap] = len(runner.compile(circuit))
        finally:
            runner.close()

    assert counts[0] == len(list(circuit.all_operations()))
    assert counts[4] < counts[2] < counts[0]


def test_sampling_matches_the_marginal(fusion):
    """GHZ: every shot must be all-zeros or all-ones, roughly 50/50."""
    nqubits = 8
    qubits = cirq.LineQubit.range(nqubits)
    circuit = _ghz(qubits) + cirq.measure(*qubits, key="result")

    runner = CirqRunner(nqubits, "single", fusion_max_qubits=fusion)
    try:
        runner.compile(circuit)
        runner.apply_all()
        shots = runner.sample(2048)
        chars = runner.bit_string_matrix(shots)
    finally:
        runner.close()

    assert runner.measured == list(range(nqubits))
    assert chars.shape == (2048, nqubits)
    allowed = {0, (1 << nqubits) - 1}
    assert set(np.unique(shots).tolist()) <= allowed
    frac = float((shots == 0).mean())
    assert 0.4 < frac < 0.6


def test_measurement_bit_order_follows_the_measure_gate(fusion):
    """Bit j of the sample is measured-qubit j, not state-vector bit j."""
    qubits = cirq.LineQubit.range(3)
    # |q0=1, q1=0, q2=1>, measured in the order (q2, q0); with fusion on, the two
    # disjoint X gates arrive as one 2-qubit record
    circuit = cirq.Circuit([cirq.X(qubits[0]), cirq.X(qubits[2]),
                            cirq.measure(qubits[2], qubits[0], key="result")])
    runner = CirqRunner(3, "double", fusion_max_qubits=fusion)
    try:
        runner.compile(circuit)
        runner.apply_all()
        shots = runner.sample(4)
    finally:
        runner.close()
    assert runner.measured == [2, 0]
    assert np.all(shots == 0b11)


@pytest.mark.parametrize("precision", list(PRECISIONS))
def test_apply_all_with_initial_state(precision, fusion):
    """apply_all(initial_state=...) starts from that vector, not |0...0>.

    The vector is given in bluesv qubit order; both sides are converted to
    Cirq layout for the comparison against ``cirq.Simulator``'s own
    ``initial_state`` support (a finite-shots Pauli-path simulator feeds a
    previously computed state back in exactly like this).
    """
    nqubits = 6
    qubits = cirq.LineQubit.range(nqubits)
    circuit = _qft(qubits)
    dtype = DTYPES[precision][0]
    init = random_state(rng_for("cirqsim-initial-state", nqubits, precision),
                        nqubits, dtype)

    runner = CirqRunner(nqubits, precision, fusion_max_qubits=fusion)
    try:
        runner.compile(circuit)
        with pytest.raises(ValueError):
            runner.apply_all(initial_state=np.zeros(3, dtype=dtype))
        runner.apply_all(initial_state=init)
        ours = state_vector_to_cirq(runner.state_vector(), nqubits)
    finally:
        runner.close()

    want = cirq.Simulator(dtype=dtype).simulate(
        circuit, qubit_order=qubits,
        initial_state=np.ascontiguousarray(
            state_vector_to_cirq(init, nqubits)),
    ).final_state_vector
    np.testing.assert_allclose(ours, np.asarray(want),
                               atol=PRECISIONS[precision])
