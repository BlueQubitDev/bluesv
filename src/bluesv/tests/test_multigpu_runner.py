"""Multi-GPU ``CirqRunner`` tests.

``CirqRunner(ngpus=2)`` (and ``ngpus=4`` on a >= 4-device box)
against ``CirqRunner(ngpus=1)`` -- the single-GPU path, which the rest of
the suite pins against Cirq and real cuStateVec -- on the nine benchmark
workloads (built with the vendored
``cuquantum_benchmarks`` generators through its own Cirq frontend, exactly
what circuit mode runs), plus hand-built circuits that force index-bit swaps,
exercise the no-swap global-control path, sampling, and ``initial_state``.

Sampling equality: the shot partition mirrors the single sampler's randnum
arithmetic exactly, so runs are *identical* whenever pi is still the identity
at sample time (no swaps, or global bits only ever used as controls) and on
deterministic-outcome states like GHZ regardless of pi.  Once swaps permute
the physical bit order the cumulative distribution is walked in a different
element order, so a given randnum can select a different (equally
distributed) outcome -- those circuits are checked by histogram TVD against
the exact marginal instead.

Skipped entirely on single-GPU boxes.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest

cirq = pytest.importorskip("cirq")
cp = pytest.importorskip("cupy", reason="multi-GPU tests need GPUs + CuPy")

NDEV = cp.cuda.runtime.getDeviceCount()
pytestmark = pytest.mark.skipif(
    NDEV < 2, reason="multi-GPU runner tests need >= 2 GPUs")

QUAD = pytest.mark.skipif(NDEV < 4, reason="needs >= 4 GPUs")
#: every multi-GPU case runs at ngpus=2 and, on a >= 4-device box, at
#: ngpus=4 (two global bits; on the 4xA100 box one of them crosses the
#: non-peer device pairs and is host-staged)
NGPUS = [2, pytest.param(4, marks=QUAD)]

from bluesv.cirqsim import CirqRunner  # noqa: E402

from .conftest import random_state, random_unitary, rng_for  # noqa: E402

#: single-GPU agreement tolerance: the multi-GPU path replays the *same*
#: fused records with the same kernels -- swaps move amplitudes bit-exactly
#: and remapping target bits does not change the per-amplitude arithmetic --
#: so agreement is expected at fp-noise level, not accumulated-error level
ATOL = {"single": 1e-6, "double": 1e-12}

WORKLOADS = ["ghz", "hidden_shift", "iqft", "qaoa", "qft", "qpe",
             "quantum_volume", "random", "simon"]

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))))
_VENDOR = os.path.join(_REPO, "vendor", "cuQuantum", "benchmarks")


def _benchmark_circuit(name, nqubits):
    """One benchmark workload as a Cirq circuit, via the vendored suite."""
    if _VENDOR not in sys.path:
        sys.path.insert(0, _VENDOR)
    pytest.importorskip("cuquantum_benchmarks",
                        reason="vendored cuquantum_benchmarks not importable")
    from cuquantum_benchmarks.config import benchmarks
    from cuquantum_benchmarks.frontends.frontend_cirq import Cirq

    bench = benchmarks[name]
    seq = bench["benchmark"].generateGatesSequence(nqubits, bench["config"])
    return Cirq(nqubits, bench["config"]).generateCircuit(seq)


def _run(circuit, nqubits, precision, ngpus, fusion=4, initial_state=None):
    """(state vector, engine ``swap_stats()`` dict or None) for one runner."""
    runner = CirqRunner(nqubits, precision, fusion_max_qubits=fusion,
                        ngpus=ngpus)
    try:
        runner.compile(circuit)
        runner.apply_all(initial_state=initial_state)
        sv = runner.state_vector()
        stats = (None if runner._multi is None else
                 runner._multi.swap_stats())
    finally:
        runner.close()
    return sv, stats


def _check_split_counters(stats):
    """The M6 per-class counters partition the totals."""
    assert stats["swap_pairs"] == (stats["swap_pairs_peer"]
                                   + stats["swap_pairs_host"])
    assert stats["swap_bytes"] == (stats["swap_bytes_peer"]
                                   + stats["swap_bytes_host"])
    assert stats["swap_s"] == stats["swap_s_peer"] + stats["swap_s_host"]
    assert stats["swap_s_peer"] >= 0 and stats["swap_s_host"] >= 0


def _sample(circuit, nqubits, nshots, ngpus, fusion=4):
    runner = CirqRunner(nqubits, "single", fusion_max_qubits=fusion,
                        ngpus=ngpus)
    try:
        runner.compile(circuit)
        runner.apply_all()
        return runner.sample(nshots)
    finally:
        runner.close()


# ==================================================== workload equivalence

@pytest.mark.parametrize("ngpus", NGPUS)
@pytest.mark.parametrize("name", WORKLOADS)
def test_workloads_match_single_gpu(name, ngpus):
    """All nine circuit-mode workloads at n=20, C64 (also at ngpus=4)."""
    nqubits = 20
    circuit = _benchmark_circuit(name, nqubits)
    want, _ = _run(circuit, nqubits, "single", ngpus=1)
    got, stats = _run(circuit, nqubits, "single", ngpus=ngpus)
    print(f"[swap-stats] {name} x{ngpus}: {stats['swap_pairs']} pairs in "
          f"{stats['swap_calls']} swaps ({stats['swap_pairs_peer']} peer, "
          f"{stats['swap_pairs_host']} host)")
    _check_split_counters(stats)
    np.testing.assert_allclose(got, want, atol=ATOL["single"], rtol=0)


@pytest.mark.parametrize("ngpus", NGPUS)
@pytest.mark.parametrize("name", ["qft", "quantum_volume"])
def test_workloads_match_single_gpu_double(name, ngpus):
    nqubits = 20
    circuit = _benchmark_circuit(name, nqubits)
    want, _ = _run(circuit, nqubits, "double", ngpus=1)
    got, _ = _run(circuit, nqubits, "double", ngpus=ngpus)
    np.testing.assert_allclose(got, want, atol=ATOL["double"], rtol=0)


# ======================================================== forced-swap paths

def _swap_heavy_circuit(nqubits, measured=None):
    """Targets on the top (global) qubits, a gate spanning global+local, and
    a controlled gate whose control is global.  ``measured`` picks the
    measurement-gate qubit indices (default: all, in order)."""
    rng = rng_for("mg-swap-heavy", nqubits)
    q = cirq.LineQubit.range(nqubits)
    top, sub = q[nqubits - 1], q[nqubits - 2]
    u2 = random_unitary(rng, 4, np.complex128)
    u1 = random_unitary(rng, 2, np.complex128)
    meas = q if measured is None else [q[i] for i in measured]
    return cirq.Circuit(
        [cirq.H(b) for b in q]
        + [cirq.MatrixGate(u2, name="U2").on(top, q[3]),   # global+local span
           cirq.T(top),                                    # global target
           cirq.CNOT(sub, top),
           cirq.MatrixGate(u1, name="U1").on(q[2]).controlled_by(top),
           cirq.rx(0.7).on(q[1]),
           cirq.measure(*meas, key="m")])


@pytest.mark.parametrize("ngpus", NGPUS)
@pytest.mark.parametrize("fusion", [4, 0], ids=["fused", "unfused"])
@pytest.mark.parametrize("precision", ["single", "double"])
def test_forced_swaps_match_single_gpu(precision, fusion, ngpus):
    nqubits = 10
    circuit = _swap_heavy_circuit(nqubits)
    want, _ = _run(circuit, nqubits, precision, ngpus=1, fusion=fusion)
    got, stats = _run(circuit, nqubits, precision, ngpus=ngpus,
                      fusion=fusion)
    assert stats["swap_calls"] > 0, "circuit was built to force swaps"
    _check_split_counters(stats)
    np.testing.assert_allclose(got, want, atol=ATOL[precision], rtol=0)


@pytest.mark.parametrize("ngpus", NGPUS)
def test_engine_topology_and_device_order(ngpus):
    """The engine's device order and per-global-bit map agree with the
    driver's P2P matrix, and the greedy order gives the low global bit at
    least as many peer-connected pairs as the high one (on the
    4xA100 box bit 0 is the NVLink pair, bit 1 the host-staged one)."""
    from bluesv.gpu.multisv import device_pairs_for_global_bit

    runner = CirqRunner(10, "single", ngpus=ngpus)
    try:
        eng = runner._multi
        assert sorted(eng.devices) == list(range(ngpus))
        assert [a.device.id for a in eng.msv.sub_svs] == eng.devices
        assert len(eng.topology) == eng.n_global
        rt = cp.cuda.runtime
        for k, prs in enumerate(eng.topology):
            assert [(a, b) for a, b, _ in prs] == \
                device_pairs_for_global_bit(eng.devices, k)
            assert len(prs) == ngpus // 2
            for a, b, ok in prs:
                assert ok == bool(rt.deviceCanAccessPeer(a, b)
                                  and rt.deviceCanAccessPeer(b, a))
        n_peer = [sum(ok for _, _, ok in prs) for prs in eng.topology]
        assert all(n_peer[k] >= n_peer[k + 1]
                   for k in range(len(n_peer) - 1))
        host_bits = {k for k, prs in enumerate(eng.topology)
                     if any(not ok for _, _, ok in prs)}
        assert eng.host_global_bits == host_bits
        assert (eng.msv.nonpeer_transport == "host") == bool(host_bits)
    finally:
        runner.close()


@pytest.mark.parametrize("ngpus", NGPUS)
def test_swap_counters_split_by_bit_class(ngpus):
    """``swap_*_peer`` / ``swap_*_host`` partition the totals; the swap-heavy
    circuit targets the top qubit, which starts on the highest global bit,
    so when that bit is host-staged the host counters are non-zero."""
    nqubits = 10
    circuit = _swap_heavy_circuit(nqubits)
    runner = CirqRunner(nqubits, "single", ngpus=ngpus)
    try:
        runner.compile(circuit)
        runner.apply_all()
        eng = runner._multi
        stats = eng.swap_stats()
        _check_split_counters(stats)
        assert stats["swap_calls"] > 0
        top_bit = eng.n_global - 1
        if top_bit in eng.host_global_bits:
            assert stats["swap_pairs_host"] > 0
            assert stats["swap_bytes_host"] > 0
            assert eng.msv.stager_stats[1] > 0
        else:
            assert stats["swap_pairs_host"] == 0
            assert stats["swap_s_host"] == 0.0
        if not eng.host_global_bits:
            assert stats["swap_pairs_peer"] == stats["swap_pairs"]
        runner.apply_all()            # counters reset per apply_all
        again = eng.swap_stats()
        assert again["swap_calls"] == stats["swap_calls"]
        assert again["swap_pairs_host"] == stats["swap_pairs_host"]
        _check_split_counters(again)
    finally:
        runner.close()


@pytest.mark.parametrize("ngpus", NGPUS)
def test_global_controls_never_force_a_swap(ngpus):
    """Controls on the global bit gate the device launches instead of moving
    data; a random initial state populates both control branches so the
    device-skip logic is actually observable."""
    nqubits = 10
    rng = rng_for("mg-global-ctrl", nqubits)
    init = random_state(rng, nqubits, np.complex64)
    q = cirq.LineQubit.range(nqubits)
    top = q[nqubits - 1]
    u1 = random_unitary(rng, 2, np.complex128)
    u2 = random_unitary(rng, 4, np.complex128)
    circuit = cirq.Circuit([
        cirq.MatrixGate(u1, name="A").on(q[3]).controlled_by(top),
        cirq.MatrixGate(u1, name="B").on(q[0]).controlled_by(
            top, control_values=[0]),
        cirq.MatrixGate(u2, name="C").on(q[1], q[5]).controlled_by(
            top, q[4], control_values=[1, 0]),   # global + local control mix
    ])
    # fusion off: fusing a controlled record densifies the control into a
    # target, which would (correctly) force a swap -- the no-swap contract
    # being pinned here is per *record*
    want, _ = _run(circuit, nqubits, "single", ngpus=1, fusion=0,
                   initial_state=init)
    got, stats = _run(circuit, nqubits, "single", ngpus=ngpus, fusion=0,
                      initial_state=init)
    assert (stats["swap_calls"], stats["swap_pairs"]) == (0, 0), \
        "global controls must not emit swaps"
    np.testing.assert_allclose(got, want, atol=ATOL["single"], rtol=0)


# ================================================================ sampling

@pytest.mark.parametrize("ngpus", NGPUS)
def test_sampling_identical_when_no_swaps(ngpus):
    """Local-only gates keep pi = identity, so the per-device partition
    reproduces the single sampler's randnum walk shot for shot.  The measure
    gate scrambles the key order and includes the untouched global qubit
    (constant 0 through the global-bit OR path); at ngpus=4 qubit 8 is the
    second global bit, with real 1s from its H."""
    nqubits = 10
    q = cirq.LineQubit.range(nqubits)
    circuit = cirq.Circuit(
        [cirq.H(q[i]) for i in range(nqubits - 1)]
        + [cirq.T(q[2]), cirq.CZ(q[0], q[4]), cirq.rx(0.3).on(q[6]),
           cirq.CNOT(q[1], q[7]),
           cirq.measure(q[9], q[3], q[0], q[8], q[5], key="m")])
    want = _sample(circuit, nqubits, 4096, ngpus=1)
    got = _sample(circuit, nqubits, 4096, ngpus=ngpus)
    np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("ngpus", NGPUS)
def test_sampling_identical_on_ghz_despite_swaps(ngpus):
    """GHZ forces one swap (CNOT targeting the top qubit) but has amplitude
    only at |0...0> and |1...1>, whose cumulative order no bit permutation
    can change -- so shots stay identical, and the all-ones outcome checks
    the global-bit OR against real 1s."""
    nqubits = 10
    q = cirq.LineQubit.range(nqubits)
    circuit = cirq.Circuit(
        [cirq.H(q[0])]
        + [cirq.CNOT(q[i], q[i + 1]) for i in range(nqubits - 1)]
        + [cirq.measure(*q, key="m")])
    want = _sample(circuit, nqubits, 4096, ngpus=1)
    got = _sample(circuit, nqubits, 4096, ngpus=ngpus)
    np.testing.assert_array_equal(got, want)
    assert set(np.unique(got)) == {0, (1 << nqubits) - 1}


def _tvd_vs_exact(circuit, nqubits, meas, nshots, ngpus):
    sv, _ = _run(circuit, nqubits, "single", ngpus=1)
    probs = np.abs(sv.astype(np.complex128)) ** 2
    idx = np.arange(1 << nqubits)
    word = np.zeros(idx.size, dtype=np.int64)
    for j, b in enumerate(meas):
        word |= ((idx >> b) & 1) << j
    exact = np.bincount(word, weights=probs, minlength=1 << len(meas))
    exact /= exact.sum()

    shots = _sample(circuit, nqubits, nshots, ngpus=ngpus)
    emp = np.bincount(shots, minlength=1 << len(meas)) / nshots
    return 0.5 * np.abs(emp - exact).sum()


@pytest.mark.parametrize("ngpus", NGPUS)
def test_sampling_distribution_after_swaps(ngpus):
    """Swaps permute the cumulative-distribution walk order, so per-shot
    equality is out; the multi-GPU histogram must still match the exact
    marginal of the (single-GPU-verified) state."""
    nqubits, nshots = 10, 32768
    meas = [9, 5, 0, 3]
    circuit = _swap_heavy_circuit(nqubits, measured=meas)
    tvd = _tvd_vs_exact(circuit, nqubits, meas, nshots, ngpus)
    assert tvd < 0.03, f"TVD {tvd} vs exact marginal"


@QUAD
def test_sampling_two_global_bits_after_swaps():
    """Both global bits measured (qubits 9 and 8 at ngpus=4), both carrying
    real 1s and both swapped by the circuit, so the per-device global-bit OR
    into the output words is checked with two bits at once."""
    nqubits, nshots = 10, 32768
    meas = [8, 2, 9, 6]
    rng = rng_for("mg-two-global", nqubits)
    q = cirq.LineQubit.range(nqubits)
    u2 = random_unitary(rng, 4, np.complex128)
    circuit = cirq.Circuit(
        [cirq.H(b) for b in q]
        + [cirq.MatrixGate(u2, name="U2").on(q[9], q[8]),  # both global bits
           cirq.rx(0.4).on(q[8]),
           cirq.CNOT(q[2], q[9]),
           cirq.MatrixGate(u2, name="U2b").on(q[6], q[9]),
           cirq.measure(*[q[i] for i in meas], key="m")])
    tvd = _tvd_vs_exact(circuit, nqubits, meas, nshots, 4)
    assert tvd < 0.03, f"TVD {tvd} vs exact marginal"


# ============================================================ initial state

@pytest.mark.parametrize("ngpus", NGPUS)
@pytest.mark.parametrize("precision", ["single", "double"])
def test_initial_state_matches_single_gpu(precision, ngpus):
    nqubits = 10
    dtype = np.complex64 if precision == "single" else np.complex128
    init = random_state(rng_for("mg-initial", nqubits, precision), nqubits,
                        dtype)
    circuit = _swap_heavy_circuit(nqubits)
    want, _ = _run(circuit, nqubits, precision, ngpus=1, initial_state=init)
    got, _ = _run(circuit, nqubits, precision, ngpus=ngpus,
                  initial_state=init)
    np.testing.assert_allclose(got, want, atol=ATOL[precision], rtol=0)


@pytest.mark.parametrize("ngpus", NGPUS)
def test_initial_state_shape_is_validated(ngpus):
    runner = CirqRunner(6, "single", ngpus=ngpus)
    try:
        runner.compile(cirq.Circuit([cirq.H(cirq.LineQubit(0))]))
        with pytest.raises(ValueError):
            runner.apply_all(initial_state=np.zeros(3, dtype=np.complex64))
    finally:
        runner.close()


# ============================================================== validation

def test_bad_ngpus_is_rejected():
    with pytest.raises(ValueError):
        CirqRunner(8, "single", ngpus=3)          # not a power of two
    with pytest.raises(ValueError):
        CirqRunner(8, "single", ngpus=2 * NDEV)   # more than visible
