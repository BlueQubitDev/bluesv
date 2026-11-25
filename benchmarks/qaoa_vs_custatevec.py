"""Head-to-head on the *identical* gate list: bluesv.gpu vs real cuStateVec.

    PYTHONPATH=src:.:benchmarks python benchmarks/qaoa_vs_custatevec.py --nqubits 30 --p 5

``benchmarks/qaoa_vs_qsim.py`` measures two simulators; this measures two
libraries.  qsim always folds 1-qubit gates into adjacent 2-qubit gates -- even
at max_fused_gate_size=1 -- so no qsim setting gives an unfused run, and none of
its numbers isolate kernel quality.  Here both libraries execute exactly the
same op list (the one ``bluesv.cirqsim.CirqRunner`` compiles from the QAOA
circuit) on a device-resident state vector, with no fusion on either side and no
host round trips inside the timed region.  The ratio is therefore a direct
kernel-and-dispatch comparison at the largest qubit count that fits.

This is the C4 (bandwidth) evidence on a real workload rather than on the api
sweep's synthetic single-call configs.
"""
import argparse
import gc
import time

import numpy as np
import cupy as cp

from cuquantum import ComputeType, cudaDataType
from cuquantum import custatevec as cusv

from qaoa_vs_qsim import build_qaoa, rev_bits
from bluesv.cirqsim import CirqRunner

ROW = 1  # custatevec.MatrixLayout.ROW


def run_real(ops, n, dtype, repeats):
    """Replay the compiled op list through NVIDIA's cuStateVec."""
    handle = cusv.create()
    sv = cp.empty(1 << n, dtype=dtype)
    cdt = cudaDataType.CUDA_C_32F
    ct = ComputeType.COMPUTE_32F

    # Host-side marshalling is hoisted out of the timed loop, matching what
    # CirqRunner.compile() does for bluesv; the matrices must stay alive.
    prepared = []
    for matrix, targets, controls, values in ops:
        buf = np.ascontiguousarray(np.asarray(matrix).reshape(-1), dtype=dtype)
        ws = cusv.apply_matrix_get_workspace_size(
            handle, cdt, n, buf.ctypes.data, cdt, ROW, 0,
            len(targets), len(controls), ct)
        assert ws == 0, f"unexpected workspace {ws}"
        prepared.append((buf, list(targets), list(controls), list(values)))

    times = []
    for r in range(repeats):
        sv.fill(0)
        sv[0] = 1
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        for buf, targets, controls, values in prepared:
            cusv.apply_matrix(
                handle, sv.data.ptr, cdt, n, buf.ctypes.data, cdt, ROW, 0,
                targets, len(targets), controls, values, len(controls), ct, 0, 0)
        cp.cuda.Device().synchronize()
        times.append(time.perf_counter() - t0)
        print(f"[real cusv] run {r}: {times[-1]:.3f} s", flush=True)
    return handle, sv, times


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nqubits", type=int, default=30)
    ap.add_argument("--p", type=int, default=5)
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--nsamples", type=int, default=4096)
    args = ap.parse_args()
    n, p = args.nqubits, args.p

    circuit, nops = build_qaoa(n, p)
    print(f"[circuit] {n} qubits, p={p}, {nops} ops", flush=True)
    rng = np.random.default_rng(0)
    idx = cp.asarray(rev_bits(rng.integers(0, 1 << n, size=args.nsamples,
                                           dtype=np.int64), n))

    import cirq
    wq = cirq.LineQubit.range(12)
    warm = CirqRunner(12, precision="single")   # NVRTC JIT, off the clock
    warm.compile(cirq.Circuit([cirq.H(x) for x in wq]
                              + [cirq.CNOT(wq[0], wq[1]), cirq.rz(0.3)(wq[2])]))
    warm.apply_all()
    cp.cuda.Device().synchronize()
    warm.close()

    # fusion off on purpose: this script's whole point is one *unfused* op list
    # executed by two libraries, so the ratio is kernels and dispatch only
    runner = CirqRunner(n, precision="single", fusion_max_qubits=0)
    ops = runner.compile(circuit)
    blue_times = []
    for r in range(args.repeats):
        cp.cuda.Device().synchronize()
        t0 = time.perf_counter()
        runner.apply_all()
        cp.cuda.Device().synchronize()
        blue_times.append(time.perf_counter() - t0)
        print(f"[bluesv]    run {r}: {blue_times[-1]:.3f} s", flush=True)
    blue_amps = cp.asnumpy(runner.sv[idx])
    runner.close()
    del runner
    gc.collect()
    cp.get_default_memory_pool().free_all_blocks()

    handle, sv, real_times = run_real(ops, n, np.complex64, args.repeats)
    real_amps = cp.asnumpy(sv[idx])
    cusv.destroy(handle)

    d = np.abs(blue_amps - real_amps)
    print(f"\n=== agreement on {args.nsamples} amplitudes (identical op list) ===")
    print(f"max |delta| = {d.max():.3e},  mean |delta| = {d.mean():.3e}, "
          f"max |amp| = {np.abs(real_amps).max():.3e}")

    b, rl = min(blue_times), min(real_times)
    traffic = nops * 2 * (1 << n) * 8 / 1e9   # one read + one write per call
    print(f"\n=== timing, {nops} unfused apply_matrix calls "
          f"(best of {args.repeats}) ===")
    print(f"real cuStateVec : {rl:7.3f} s  ({1e3*rl/nops:.3f} ms/call, "
          f"{traffic/rl:.0f} GB/s)")
    print(f"bluesv.gpu      : {b:7.3f} s  ({1e3*b/nops:.3f} ms/call, "
          f"{traffic/b:.0f} GB/s)   ratio {b/rl:.2f}x")


if __name__ == "__main__":
    main()
