"""Bandwidth / throughput benchmark of a bluesv CPU native module
(``apply_matrix`` k=1..4 full passes, one controlled gate, and the L2-blocked
``apply_run`` path -- the entry points CpuStateVec.apply_records actually
calls).  Loads the extension by path so two builds (e.g. AVX-512 vs AVX2)
can be compared without touching the package.

    python bench_native.py --module path/to/_native.so --label avx512 \
        --dtype complex64 --n 20 22 24 26 28 29 30 --threads 20

Per gate: median seconds, effective bandwidth = bytes read + written of the
touched state vector / time (GB/s, 1e9), and GFLOP/s (8 real flops per
complex multiply-add; a k-target dense gate is 2**(n+k) MACs, halved per
high control bit whose blocks the kernel skips).
"""
import argparse
import importlib.util
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/path/to/bluesv"
DEFAULT_MODULE = os.path.join(REPO, "bluesv/cpu/_native.cpython-311-x86_64-linux-gnu.so")
LOW_BITS = {np.dtype(np.complex64): 3, np.dtype(np.complex128): 2}  # vector lanes


def load_module(path):
    """Import the extension by path.  The pybind module name (PyInit_<name>)
    is taken from the file's basename, e.g. _native_avx2.cpython-311-....so
    -> _native_avx2; fall back to the package's name ``_native``."""
    names = [os.path.basename(path).split(".")[0], "_native"]
    err = None
    for name in dict.fromkeys(names):
        try:
            spec = importlib.util.spec_from_file_location(name, path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return mod
        except ImportError as e:
            err = e
    raise err


def random_state(n, dtype, rng):
    """Normalized random state, generated in chunks so the temporary stays small."""
    real = np.dtype(dtype).type(0).real.dtype
    sv = np.empty(1 << n, dtype=dtype)
    view = sv.view(real)
    step = 1 << 26
    for i in range(0, view.size, step):
        view[i:i + step] = rng.standard_normal(size=min(step, view.size - i), dtype=real)
    norm = 0.0
    for i in range(0, view.size, step):
        c = view[i:i + step].astype(np.float64)
        norm += float(np.dot(c, c))
    view *= real.type(1.0 / np.sqrt(norm))
    return sv


def unitary(k, dtype, rng):
    dim = 1 << k
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return np.ascontiguousarray(q.astype(dtype))


def timeit(fn, reps):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts)), float(min(ts)), ts


def gate_list(n, dtype):
    """(name, k, targets, controls, values) for the full-pass cases."""
    lb = LOW_BITS[np.dtype(dtype)]
    mid = n // 2
    g = [
        ("k1 t=0", [0], [], []),
        (f"k1 t={mid}", [mid], [], []),
        (f"k1 t={n-1}", [n - 1], [], []),
        (f"k2 t=(0,{n-1})", [0, n - 1], [], []),
        (f"k2 t=({mid},{n-1})", [mid, n - 1], [], []),
        (f"k2 t=({n-2},{n-1})", [n - 2, n - 1], [], []),
        (f"k4 t=(3,9,15,{n-1})", [3, 9, 15, n - 1], [], []),
        (f"k4 t=({n-4}..{n-1})", [n - 4, n - 3, n - 2, n - 1], [], []),
        (f"k1 t={n-1} c={mid}", [n - 1], [mid], [1]),
        (f"k2 t=({mid},{n-1}) c={lb}", [mid, n - 1], [lb], [1]),
    ]
    return g


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--module", default=DEFAULT_MODULE)
    ap.add_argument("--dtype", default="complex64", choices=["complex64", "complex128"])
    ap.add_argument("--n", type=int, nargs="+", default=[20, 22, 24, 26, 28, 29, 30])
    ap.add_argument("--threads", type=int, nargs="+", default=None,
                    help="thread counts to sweep (default: the module's num_threads())")
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--label", default="native")
    ap.add_argument("--gates", default="all",
                    help="comma list of substrings; only gates whose name contains one are run "
                         "('run' selects the apply_run case)")
    ap.add_argument("--no-run", action="store_true", help="skip the apply_run (blocked) case")
    ap.add_argument("--out", default=None, help="JSON path (default <script dir>/bench_<label>.json)")
    args = ap.parse_args()

    mod = load_module(args.module)
    dtype = np.dtype(args.dtype)
    itemsize = dtype.itemsize
    threads_list = args.threads or [mod.num_threads()]
    out = args.out or os.path.join(HERE, f"bench_{args.label}.json")
    sel = None if args.gates == "all" else [s.strip() for s in args.gates.split(",")]
    want = lambda name: sel is None or any(s in name for s in sel)
    rng = np.random.default_rng(0)
    rows = []
    hdr = f"{'n':>2} {'thr':>3} {'gate':28s} {'median s':>10} {'GB/s':>8} {'GFLOP/s':>8}"
    print(f"module {args.module}\nlabel {args.label} dtype {dtype} has_avx512={getattr(mod, 'has_avx512', lambda: 'n/a')()}")
    block_bits = 16 if dtype == np.complex64 else 15  # schedule.default_block_bits

    for n in args.n:
        t0 = time.perf_counter()
        sv = random_state(n, dtype, rng)
        print(f"\n# n={n}: state {(1 << n) * itemsize / 2**30:.2f} GiB, allocated in {time.perf_counter() - t0:.1f} s")
        print(hdr)
        gates = [(nm, unitary(len(t), dtype, rng), t, c, v) for nm, t, c, v in gate_list(n, dtype) if want(nm)]
        run_recs = None
        if not args.no_run and want("run"):
            nrec = 8
            run_recs = [(unitary(2, dtype, rng), [int(b) for b in rng.permutation(block_bits)[:2]], [], [])
                        for _ in range(nrec)]
        for thr in threads_list:
            mod.set_num_threads(thr)
            for name, m, t, c, v in gates:
                k = len(t)
                high_ctrl = sum(1 for b in c if b >= LOW_BITS[dtype])
                bytes_touched = 2.0 * (1 << (n - high_ctrl)) * itemsize
                flops = 8.0 * (1 << (n + k - high_ctrl))
                med, best, ts = timeit(lambda: mod.apply_matrix(sv, n, m, t, c, v), args.reps)
                row = dict(label=args.label, n=n, dtype=str(dtype), threads=thr, gate=name, k=k,
                           targets=t, controls=c, median_s=med, min_s=best, times=ts,
                           gbps=bytes_touched / med / 1e9, gflops=flops / med / 1e9)
                rows.append(row)
                print(f"{n:2d} {thr:3d} {name:28s} {med:10.4f} {row['gbps']:8.1f} {row['gflops']:8.1f}")
            if run_recs is not None and n >= block_bits:
                nrec = len(run_recs)
                med, best, ts = timeit(lambda: mod.apply_run(sv, n, block_bits, run_recs), args.reps)
                bytes_touched = 2.0 * (1 << n) * itemsize          # one DRAM pass for the whole run
                flops = nrec * 8.0 * (1 << (n + 2))
                name = f"run {nrec}xk2 <{block_bits} (per rec)"
                row = dict(label=args.label, n=n, dtype=str(dtype), threads=thr, gate=name, k=2,
                           nrec=nrec, block_bits=block_bits, median_s=med / nrec, min_s=best / nrec,
                           run_s=med, times=ts, gbps=bytes_touched / med / 1e9, gflops=flops / med / 1e9)
                rows.append(row)
                print(f"{n:2d} {thr:3d} {name:28s} {med / nrec:10.4f} {row['gbps']:8.1f} {row['gflops']:8.1f}"
                      f"   (whole run {med:.4f} s; GB/s is the run's single pass)")
        del sv

    with open(out, "w") as f:
        json.dump(dict(module=args.module, label=args.label, dtype=str(dtype), rows=rows), f, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
