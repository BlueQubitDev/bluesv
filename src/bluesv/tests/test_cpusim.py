"""Cross-check the Cirq -> bluesv.cpu driver against Cirq's own simulator.

The CPU twin of ``test_cirqsim.py`` (docs/decisions/0003-cpu-numba-avx.md, milestone CPU3):
the same endianness gates, run against :class:`bluesv.cpusim.CpuRunner`.  The
lowering itself is shared with ``CirqRunner`` via :mod:`bluesv.lower`, so on a
CPU-only box these tests *are* the lowering-parity proof; when cupy is present
the explicit record-for-record comparison at the bottom runs too.

The circuit builders are restated from ``test_cirqsim.py`` rather than
imported, because that module ``importorskip``s cupy at import time and this
one must collect without it.
"""

from __future__ import annotations

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")
pytest.importorskip("bluesv.cpu", exc_type=ImportError)  # ImportError names the missing extension / AVX2+FMA

from bluesv.cpusim import DTYPES, CpuRunner, state_vector_to_cirq  # noqa: E402
from bluesv.lower import (  # noqa: E402
    _cpu_fusion_cap,
    lower_circuit,
    split_block_diagonal,
)

from .conftest import HAVE_GPU, random_state, random_unitary, rng_for  # noqa: E402

#: absolute tolerance against ``cirq.Simulator`` at the same precision
PRECISIONS = {"double": 1e-10, "single": 2e-5}


@pytest.fixture(params=[4, "auto", 0], ids=["fused", "auto", "unfused"])
def fusion(request):
    """``fusion_max_qubits``: cap 4, the default (cap 3 or 4 by thread
    count), and fusion disabled."""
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
    """1q/2q/3q gates, controlled ``MatrixGate``s, and an op too wide to fuse."""
    rng = rng_for("cpusim-random", nqubits, ngates, seed)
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

    runner = CpuRunner(nqubits, precision, fusion_max_qubits=fusion)
    try:
        runner.compile(circuit)
        runner.apply_all()
        ours = state_vector_to_cirq(runner.state_vector(), nqubits)
    finally:
        runner.close()

    want = cirq.Simulator(dtype=DTYPES[precision][0].type).simulate(
        circuit, qubit_order=qubits).final_state_vector
    np.testing.assert_allclose(ours, np.asarray(want),
                               atol=PRECISIONS[precision])


@pytest.mark.parametrize("seed", [0, 1, 2])
@pytest.mark.parametrize("precision", list(PRECISIONS))
def test_random_circuits_match_cirq_simulator(seed, precision, fusion):
    """10 qubits of mixed widths, controls, and cluster boundaries."""
    nqubits = 10
    qubits = cirq.LineQubit.range(nqubits)
    circuit = _random_mixed(nqubits, 40, seed)

    runner = CpuRunner(nqubits, precision, fusion_max_qubits=fusion)
    try:
        ops = list(runner.compile(circuit))
        runner.apply_all()
        ours = state_vector_to_cirq(runner.state_vector(), nqubits)
    finally:
        runner.close()

    # the 5-qubit controlled op cannot fuse at cap 4, so peeled controls must
    # survive fusion and hit the engine's control path
    assert any(controls for _, _, controls, _ in ops)

    want = cirq.Simulator(dtype=DTYPES[precision][0].type).simulate(
        circuit, qubit_order=qubits).final_state_vector
    np.testing.assert_allclose(ours, np.asarray(want),
                               atol=PRECISIONS[precision])


def test_the_fusion_cap_is_a_knob_on_compile(monkeypatch):
    """Fusion shrinks the call count, and ``0`` gives back the lowering
    (without the block-diagonal split, which adds records back)."""
    monkeypatch.setenv("BLUESV_CPU_SPLIT", "0")
    nqubits = 10
    circuit = _qft(cirq.LineQubit.range(nqubits))
    counts = {}
    for cap in (0, 2, 4):
        runner = CpuRunner(nqubits, "double", fusion_max_qubits=cap)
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

    runner = CpuRunner(nqubits, "single", fusion_max_qubits=fusion)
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
    circuit = cirq.Circuit([cirq.X(qubits[0]), cirq.X(qubits[2]),
                            cirq.measure(qubits[2], qubits[0], key="result")])
    runner = CpuRunner(3, "double", fusion_max_qubits=fusion)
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
    """apply_all(initial_state=...) starts from that vector, not |0...0>."""
    nqubits = 6
    qubits = cirq.LineQubit.range(nqubits)
    circuit = _qft(qubits)
    dtype = DTYPES[precision][0]
    init = random_state(rng_for("cpusim-initial-state", nqubits, precision),
                        nqubits, dtype)

    runner = CpuRunner(nqubits, precision, fusion_max_qubits=fusion)
    try:
        runner.compile(circuit)
        with pytest.raises(ValueError):
            runner.apply_all(initial_state=np.zeros(3, dtype=dtype))
        runner.apply_all(initial_state=init)
        ours = state_vector_to_cirq(runner.state_vector(), nqubits)
    finally:
        runner.close()

    want = cirq.Simulator(dtype=dtype.type).simulate(
        circuit, qubit_order=qubits,
        initial_state=np.ascontiguousarray(
            state_vector_to_cirq(init, nqubits)),
    ).final_state_vector
    np.testing.assert_allclose(ours, np.asarray(want),
                               atol=PRECISIONS[precision])


def test_compile_is_the_shared_lowering(fusion):
    """CpuRunner.compile returns exactly ``bluesv.lower.lower_circuit``'s
    records -- the parity that pins both runners to one lowering."""
    nqubits = 10
    qubits = cirq.LineQubit.range(nqubits)
    circuit = _mixed(qubits[:5]) + _qft(qubits) + cirq.measure(*qubits[:4],
                                                               key="m")
    runner = CpuRunner(nqubits, "single", fusion_max_qubits=fusion)
    try:
        ops = runner.compile(circuit)
        want_ops, want_measured = lower_circuit(
            circuit, nqubits, runner.dtype, runner.fusion_max_qubits,
            split_min_bit=runner._split_min_bit())
        assert runner.measured == want_measured == [0, 1, 2, 3]
        assert len(ops) == len(want_ops)
        for (m, t, c, v), (wm, wt, wc, wv) in zip(ops, want_ops):
            np.testing.assert_array_equal(m, wm)
            assert (t, c, v) == (wt, wc, wv)
    finally:
        runner.close()


@pytest.mark.skipif(not HAVE_GPU, reason="record-for-record comparison "
                    "against CirqRunner needs cupy")
@pytest.mark.parametrize("split", [False, True])
def test_lowering_matches_cirqrunner(fusion, split, monkeypatch):
    """On a GPU box, CirqRunner.compile and CpuRunner.compile share one
    lowering: record for record at the same integer cap without the CPU's
    block-diagonal split, and the same circuit (final state) otherwise --
    the split, and "auto" picking its cap by thread count (3 or 4), are CPU-only
    rewrites of the same product."""
    from bluesv.cirqsim import CirqRunner

    monkeypatch.setenv("BLUESV_CPU_SPLIT", "1" if split else "0")
    nqubits = 10
    circuit = _random_mixed(nqubits, 30, 3) + cirq.measure(
        *cirq.LineQubit.range(4), key="m")
    cpu = CpuRunner(nqubits, "single", fusion_max_qubits=fusion)
    gpu = CirqRunner(nqubits, "single", fusion_max_qubits=fusion)
    try:
        cpu_ops = cpu.compile(circuit)
        gpu_ops = gpu.compile(circuit)
        assert cpu.measured == gpu.measured
        if fusion != "auto" and not split:
            assert len(cpu_ops) == len(gpu_ops)
            for (m, t, c, v), (wm, wt, wc, wv) in zip(cpu_ops, gpu_ops):
                np.testing.assert_array_equal(m, wm)
                assert (t, c, v) == (wt, wc, wv)
        np.testing.assert_allclose(_apply_ref(cpu_ops, nqubits, np.complex64),
                                   _apply_ref(gpu_ops, nqubits, np.complex64),
                                   atol=1e-5)
    finally:
        cpu.close()
        gpu.close()


def _h_rz_cnot(qubits, depth, seed):
    rng = np.random.default_rng(seed)
    c = cirq.Circuit()
    for d in range(depth):
        c.append(cirq.H(q) for q in qubits)
        c.append(cirq.rz(rng.uniform(0, 2 * np.pi))(q) for q in qubits)
        c.append(cirq.CNOT(qubits[i], qubits[i + 1])
                 for i in range(d % 2, len(qubits) - 1, 2))
    return c


def test_auto_fusion_cap_follows_isa_and_threads(monkeypatch):
    """``"auto"`` is cap 3 below 8 threads (AVX2) or 4 (AVX-512), else 4,
    re-chosen at compile; ``BLUESV_FUSION_MAX`` pins it."""
    from bluesv.cpu.engine import NATIVE
    monkeypatch.delenv("BLUESV_FUSION_MAX", raising=False)
    assert [_cpu_fusion_cap("avx2", t) for t in (1, 7, 8)] == [3, 3, 4]
    assert [_cpu_fusion_cap("avx512", t) for t in (1, 3, 4)] == [3, 3, 4]
    circuit = _h_rz_cnot(cirq.LineQubit.range(8), 4, 3)
    old = NATIVE.num_threads()
    runner = CpuRunner(8, "single")
    try:
        for threads, cap in ((1, 3), (8, 4)):
            NATIVE.set_num_threads(threads)
            runner.compile(circuit)
            assert runner.fusion_max_qubits == cap
    finally:
        NATIVE.set_num_threads(old)
        runner.close()
    monkeypatch.setenv("BLUESV_FUSION_MAX", "2")
    assert _cpu_fusion_cap("avx2", 1) == 2


def _apply_ref(ops, nqubits, dtype):
    from bluesv.ref import apply as ref_apply
    sv = np.zeros(1 << nqubits, dtype)
    sv[0] = 1
    for m, t, c, v in ops:
        ref_apply.apply_matrix(sv, nqubits, np.asarray(m).reshape(1 << len(t), -1),
                               targets=t, controls=c, control_bit_values=v)
    return sv


@pytest.mark.parametrize("dtype", [np.complex64, np.complex128])
@pytest.mark.parametrize("min_bit", [0, 2, 3])
def test_split_block_diagonal_is_the_same_product(dtype, min_bit):
    """Splitting block-diagonal fused records (``A`` / ``B`` controlled on the
    target) leaves the circuit's product unchanged, splits only targets at or
    above ``min_bit``, and actually fires on the H/RZ/CNOT brickwork."""
    nqubits = 9
    circuit = _h_rz_cnot(cirq.LineQubit.range(nqubits), 8, 5)
    for cap in (3, 4):
        fused, _ = lower_circuit(circuit, nqubits, dtype, cap)
        split = split_block_diagonal(fused, min_bit)
        assert len(split) > len(fused)
        added = {q for (_, _, c, _) in split for q in c}
        assert all(q >= min_bit for q in added)
        atol = 1e-5 if dtype == np.complex64 else 1e-12
        np.testing.assert_allclose(_apply_ref(split, nqubits, dtype),
                                   _apply_ref(fused, nqubits, dtype), atol=atol)


def test_split_block_diagonal_cases():
    """Dense records pass through; equal blocks drop the qubit; controls and
    values of the original record are kept."""
    rng = np.random.default_rng(1)
    dense = random_unitary(rng, 4, np.complex128)
    a, b = random_unitary(rng, 2, np.complex128), random_unitary(rng, 2, np.complex128)
    bd = np.zeros((4, 4), complex)
    bd[0::2, 0::2], bd[1::2, 1::2] = a, b   # block diagonal in index bit 0
    same = np.kron(a, np.eye(2))            # A == B: qubit targets[0] is idle
    ops = [(dense.reshape(-1), [4, 5], [], []),
           (bd.reshape(-1), [4, 5], [7], [1]),
           (same.reshape(-1), [4, 5], [], [])]
    got = split_block_diagonal(ops, 3)
    assert got[0][1:] == ([4, 5], [], [])
    assert [g[1:] for g in got[1:3]] == [([5], [7, 4], [1, 0]), ([5], [7, 4], [1, 1])]
    np.testing.assert_array_equal(got[1][0].reshape(2, 2), a)
    np.testing.assert_array_equal(got[2][0].reshape(2, 2), b)
    assert got[3][1:] == ([5], [], [])
    np.testing.assert_array_equal(got[3][0].reshape(2, 2), a)
    # below min_bit: untouched
    assert len(split_block_diagonal(ops[1:2], 5)) == 1
