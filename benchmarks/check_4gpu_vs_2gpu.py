"""4-GPU vs 2-GPU check at scale: one n=30 random circuit (depth 10) on
``CirqRunner(ngpus=4)`` -- global bit 1 host-staged across the non-peer
pairs on the 4xA100 box -- against ``CirqRunner(ngpus=2)`` (one NVLink
pair), comparing the full state vectors in logical qubit order.

    python benchmarks/check_4gpu_vs_2gpu.py [--nqubits 30] [--depth 10]
"""

from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from randcirc_mem_bluesv_vs_qsim import build_random_circuit  # noqa: E402


def run(circuit, n, ngpus, precision="single"):
    import cupy as cp
    from bluesv.cirqsim import CirqRunner

    runner = CirqRunner(n, precision=precision, ngpus=ngpus)
    try:
        runner.compile(circuit)
        for d in range(ngpus):
            cp.cuda.Device(d).synchronize()
        t0 = time.perf_counter()
        runner.apply_all()
        for d in range(ngpus):
            cp.cuda.Device(d).synchronize()
        dt = time.perf_counter() - t0
        eng = runner._multi
        stats = eng.swap_stats() if eng is not None else {}
        info = dict(devices=eng.devices, topology=eng.topology,
                    host_bits=sorted(eng.host_global_bits),
                    stager=eng.msv.stager_info) if eng is not None else {}
        peak = []
        for d in range(ngpus):
            with cp.cuda.Device(d):
                free, total = cp.cuda.runtime.memGetInfo()
            peak.append(total - free)
        sv = runner.state_vector()
    finally:
        runner.close()
    return sv, dt, stats, info, peak


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nqubits", type=int, default=30)
    ap.add_argument("--depth", type=int, default=10)
    ap.add_argument("--precision", default="single")
    ap.add_argument("--ngpus", type=int, nargs=2, default=[4, 2])
    args = ap.parse_args()
    n = args.nqubits
    circuit = build_random_circuit(n, args.depth)
    itemsize = 8 if args.precision == "single" else 16
    out = {}
    for g in args.ngpus:
        sv, dt, stats, info, peak = run(circuit, n, g, args.precision)
        sub = (1 << n) * itemsize / g
        print(f"ngpus={g}: apply_all {dt:.2f} s; swap stats {stats}; "
              f"{info}; peak device used / sub-SV = "
              f"{[round(p / sub, 3) for p in peak]}", flush=True)
        out[g] = sv
    a, b = (out[g] for g in args.ngpus)
    diff = float(np.abs(a.astype(np.complex128) - b).max())
    ov = np.vdot(a, b)
    fid = float(abs(ov) ** 2 / (np.vdot(a, a).real * np.vdot(b, b).real))
    print(f"n={n} depth={args.depth} {args.precision}: max |diff| = {diff:.3e}"
          f", fidelity = {fid:.12f}, norms {np.vdot(a, a).real:.9f} "
          f"{np.vdot(b, b).real:.9f}")
    return 0 if diff < 1e-5 else 1


if __name__ == "__main__":
    sys.exit(main())
