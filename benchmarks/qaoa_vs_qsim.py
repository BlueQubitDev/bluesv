"""bluesv.gpu vs qsim's cuStateVec backend on a p=5, 30-qubit QAOA circuit.

    PYTHONPATH=src:. python benchmarks/qaoa_vs_qsim.py --nqubits 30 --p 5

This is the end-to-end, "what a user would actually type" comparison: one Cirq
circuit handed to two simulators, each fusing it its own way (ours at
``CirqRunner``'s default cap of 4; ``BLUESV_FUSION`` is the benchmark backend's
knob, this script takes the default).  It is *not* a kernel comparison -- read it
together with ``benchmarks/qaoa_vs_custatevec.py``, which pins fusion off and
drives the identical *unfused* gate list through NVIDIA's cuStateVec and through
ours, isolating the kernels.

The circuit follows the cuquantum-benchmarks QAOA generator (MaxCut on a
complete graph: per edge CNOT-Rz-CNOT, per layer an Rx mixer), but with seeded
random angles instead of that benchmark's degenerate gammas=betas=pi, so a
wrong gate cannot hide behind a trivial state.

Two fusion settings are reported for qsim: its default max_fused_gate_size=4,
and =1.  Note that =1 is *not* an unfused run -- qsim folds 1-qubit gates into
adjacent 2-qubit gates regardless of this setting -- so it still beats a truly
unfused run by ~3x.  It is a lower bound on what fusion buys, not a kernel
comparison.

Timing: for bluesv, compile() once (host) then apply_all() around a device
sync.  For qsim, wall clock around simulate() -- which includes an 8 GiB
device-to-host copy of the final state that bluesv's number does not pay -- plus
qsim's own self-reported "simu time", which excludes both fusion and that copy
and is the fairer of the two.
"""
import argparse
import gc
import os
import re
import sys
import tempfile
import time

import numpy as np

CHUNK = 1 << 24


def build_qaoa(nqubits, p, seed=7):
    """MaxCut QAOA on a complete graph; returns (circuit, n_ops)."""
    import cirq
    rng = np.random.default_rng(seed)
    q = cirq.LineQubit.range(nqubits)
    gammas = rng.uniform(0, np.pi, p)
    betas = rng.uniform(0, np.pi, p)
    ops = [cirq.H(x) for x in q]
    for layer in range(p):
        for v1 in range(nqubits):          # nx.complete_graph edge order
            for v2 in range(v1 + 1, nqubits):
                ops.append(cirq.CNOT(q[v1], q[v2]))
                ops.append(cirq.rz(gammas[layer])(q[v2]))
                ops.append(cirq.CNOT(q[v1], q[v2]))
        ops += [cirq.rx(2 * betas[layer])(x) for x in q]
    # cirq.Circuit(ops) uses EARLIEST, whose insert is O(nops * depth) and takes
    # minutes at this size; pack the moments ourselves with the same semantics.
    depth = {x: 0 for x in q}
    moments = []
    for op in ops:
        t = max(depth[x] for x in op.qubits)
        if t == len(moments):
            moments.append([])
        moments[t].append(op)
        for x in op.qubits:
            depth[x] = t + 1
    return cirq.Circuit(cirq.Moment(m) for m in moments), len(ops)


def rev_bits(idx, n):
    """cirq basis index (qubit 0 = MSB) -> bluesv index (qubit 0 = LSB)."""
    out = np.zeros_like(idx)
    for b in range(n):
        out |= ((idx >> b) & 1) << (n - 1 - b)
    return out


def norm2(sv, xp):
    """<psi|psi> accumulated in float64.

    A plain ``np.vdot`` on a complex64 array of 2**30 entries accumulates in
    float32 and comes out ~10 % low from summation error alone -- which looks
    exactly like a simulator losing norm.  Chunk it and widen.
    """
    acc = 0.0
    for i in range(0, sv.size, CHUNK):
        blk = sv[i:i + CHUNK]
        acc += float(xp.sum(blk.real.astype(np.float64) ** 2
                            + blk.imag.astype(np.float64) ** 2))
    return acc


def run_capturing_fd1(fn):
    """Call ``fn`` with fd 1 redirected; return (result, captured_text).

    qsim prints its timings from C++, so they bypass ``sys.stdout``.
    """
    sys.stdout.flush()
    saved = os.dup(1)
    with tempfile.TemporaryFile("w+b") as tmp:
        try:
            os.dup2(tmp.fileno(), 1)
            out = fn()
        finally:
            os.dup2(saved, 1)
            os.close(saved)
        tmp.seek(0)
        return out, tmp.read().decode("utf-8", "replace")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nqubits", type=int, default=30)
    ap.add_argument("--p", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--nsamples", type=int, default=4096)
    args = ap.parse_args()
    n, p = args.nqubits, args.p

    t0 = time.perf_counter()
    circuit, nops = build_qaoa(n, p)
    print(f"[circuit] {n} qubits, p={p}, {nops} ops, {len(circuit)} moments, "
          f"built in {time.perf_counter()-t0:.2f} s", flush=True)
    print(f"[circuit] state vector = {(1<<n)*8/2**30:.1f} GiB (complex64)", flush=True)

    rng = np.random.default_rng(0)
    cirq_idx = rng.integers(0, 1 << n, size=args.nsamples, dtype=np.int64)
    blue_idx = rev_bits(cirq_idx, n)

    # ----------------------------------------------------------- bluesv.gpu
    import cirq
    import cupy as cp
    from bluesv.cirqsim import CirqRunner

    # bluesv JITs its kernels with NVRTC on first use (~20 s); pay that on a
    # 12-qubit vector so it does not land inside a timed n=30 run.
    t0 = time.perf_counter()
    wq = cirq.LineQubit.range(12)
    warm = CirqRunner(12, precision="single")
    warm.compile(cirq.Circuit([cirq.H(x) for x in wq]
                              + [cirq.CNOT(wq[0], wq[1]), cirq.rz(0.3)(wq[2]),
                                 cirq.rx(0.4)(wq[3])]))
    warm.apply_all()
    cp.cuda.Device().synchronize()
    warm.close()
    print(f"[bluesv] kernel warm-up (n=12): {time.perf_counter()-t0:.1f} s", flush=True)

    runner = CirqRunner(n, precision="single")
    t0 = time.perf_counter()
    runner.compile(circuit)
    ncalls = len(runner.ops)      # fused, unless BLUESV_FUSION-style cap 0
    print(f"[bluesv] compile+fuse: {time.perf_counter()-t0:.3f} s, "
          f"{nops} ops -> {ncalls} apply_matrix calls "
          f"(cap {runner.fusion_max_qubits})", flush=True)

    blue_times = []
    for r in range(args.repeats):
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        runner.apply_all()
        cp.cuda.Device().synchronize()
        blue_times.append(time.perf_counter() - t0)
        print(f"[bluesv] run {r}: {blue_times[-1]:.3f} s", flush=True)

    blue_amps = cp.asnumpy(runner.sv[cp.asarray(blue_idx)])
    print(f"[bluesv] |psi|^2 = {norm2(runner.sv, cp):.6f}", flush=True)
    runner.close()
    del runner
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    # ---------------------------------------------------------- qsim / cusv
    import qsimcirq
    walls, simus, qsim_amps = {}, {}, None
    for nfused in (4, 1):
        sim = qsimcirq.QSimSimulator(qsimcirq.QSimOptions(
            disable_gpu=False, gpu_mode=1, max_fused_gate_size=nfused,
            verbosity=2))
        walls[nfused], simus[nfused] = [], []
        sv = None
        for r in range(args.repeats):
            t0 = time.perf_counter()
            res, text = run_capturing_fd1(lambda: sim.simulate(circuit))
            walls[nfused].append(time.perf_counter() - t0)
            m = re.search(r"simu time is ([0-9.e+-]+) seconds", text)
            simus[nfused].append(float(m.group(1)) if m else float("nan"))
            print(f"[qsim-cusv nfused={nfused}] run {r}: "
                  f"{walls[nfused][-1]:.3f} s wall (incl. D2H copy), "
                  f"{simus[nfused][-1]:.3f} s qsim-reported simu", flush=True)
            sv = np.asarray(res.final_state_vector)
            del res
        if nfused == 4:
            qsim_amps = sv[cirq_idx].copy()
            print(f"[qsim-cusv] |psi|^2 = {norm2(sv, np):.6f}", flush=True)
        del sv, sim
        gc.collect()

    # -------------------------------------------------------------- verdict
    d = np.abs(blue_amps - qsim_amps)
    print(f"\n=== agreement over {args.nsamples} random amplitudes ===")
    print(f"max |delta|  = {d.max():.3e}   (max |amp| = {np.abs(qsim_amps).max():.3e})")
    print(f"mean |delta| = {d.mean():.3e}")

    b = min(blue_times)
    print(f"\n=== timing (best of {args.repeats}) ===")
    print(f"bluesv.gpu         : {b:7.3f} s  ({1e3*b/ncalls:.3f} ms/call, "
          f"{ncalls} calls fused from {nops} ops)")
    for nfused in (4, 1):
        w, s = min(walls[nfused]), min(simus[nfused])
        print(f"qsim-cusv nfused={nfused} : {s:7.3f} s simu ({w:.3f} s wall)"
              f"  -> bluesv takes {b/s:.2f}x its simu time")
    # one pass over the state vector per *call*, so the fused count is the one
    # that turns time into bandwidth
    print(f"bluesv effective bandwidth (2 x {(1<<n)*8/2**30:.0f} GiB per call): "
          f"{ncalls * 2 * (1 << n) * 8 / b / 1e9:.0f} GB/s")


if __name__ == "__main__":
    main()
