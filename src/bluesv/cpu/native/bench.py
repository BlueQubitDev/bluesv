"""Quick timing of bluesv.cpu._native.apply_matrix and apply_run at n=26
complex64.  Run from the repo root:
    python src/bluesv/cpu/native/bench.py [n] [threads] [--json PATH]
``--json`` also writes every measured case (ms per record) to PATH.
"""
import argparse
import json
import sys
import time

import os
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..")))

from bluesv.cpu import _native

ap = argparse.ArgumentParser()
ap.add_argument("n", nargs="?", type=int, default=26)
ap.add_argument("threads", nargs="?", type=int, default=20)
ap.add_argument("--json", default=None, help="write results to this path")
args = ap.parse_args()
n, threads = args.n, args.threads
results = {"n": n, "dtype": "complex64", "threads": threads, "cases": []}


def record(name, ms, **extra):
    results["cases"].append({"name": name, "ms": ms, **extra})
_native.set_num_threads(threads)
rng = np.random.default_rng(0)
sv = (rng.normal(size=1 << n) + 1j * rng.normal(size=1 << n)).astype(np.complex64)
sv /= np.linalg.norm(sv)


def unitary(k):
    dim = 1 << k
    q, _ = np.linalg.qr(rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim)))
    return q.astype(np.complex64)


def timeit(fn, reps=5):
    fn()
    ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); ts.append(time.perf_counter() - t0)
    return 1e3 * float(np.median(ts))


# The DRAM floor for one record is a threaded in-place scale pass (one read +
# one write of the sv).  numpy's `sv *= 1` is single-threaded and sits well
# above it, so the threaded floor comes from the AVX-512 spike's `scale`
# when that module is built (bash benchmarks/spike_cpu_avx512/build.sh).
try:
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    "..", "..", "..", "..", "benchmarks", "spike_cpu_avx512"))
    import spike as _spike
except ImportError:
    _spike = None

cases = [
    ("sv *= 1 (numpy, single-thread)", lambda: sv.__imul__(1)),
]
if _spike is not None:
    cases.append(("threaded scale pass (DRAM floor)",
                  lambda: _spike.scale(sv, n, 1.0, threads)))
cases += [
    ("k=1 target 5", (1, [5], [], [])),
    ("k=1 target 25", (1, [n - 1], [], [])),
    ("k=2 targets (5,25)", (2, [5, n - 1], [], [])),
    ("k=4 targets (3,9,15,25)", (4, [3, 9, 15, n - 1], [], [])),
    ("k=4 targets (0,1,2,25)", (4, [0, 1, 2, n - 1], [], [])),
    ("k=4 (3,9,15,25) ctrl 20", (4, [3, 9, 15, n - 1], [20], [1])),
    ("k=4 (0,1,2,25) ctrl 20", (4, [0, 1, 2, n - 1], [20], [1])),
]
print(f"n={n} complex64 threads={threads} ISA={_native.ISA} (HB_MAX={_native.HB_MAX})")
for name, spec in cases:
    if callable(spec):
        fn = spec
    else:
        k, t, c, v = spec
        m = unitary(k)
        fn = lambda m=m, t=t, c=c, v=v: _native.apply_matrix(sv, n, m, t, c, v)
    ms = timeit(fn)
    record(name, ms, kind="full_pass", k=None if callable(spec) else spec[0])
    print(f"{name:32s} {ms:7.2f} ms")

# N2: a run of 8 k=4 records on bits 0..14 (so the same list is legal at every
# block size tried), applied one at a time (8 DRAM passes) vs apply_run at a
# few block sizes (one DRAM pass; each chunk of 2**block_bits amplitudes stays
# in L2 across the 8 records).
# k=4 is compute bound (~140 ns per 16-vector group single-thread, close to the
# port 0/5 budget of 512 FMAs + combines at ~2.3 GHz AVX-512 clock), so
# blocking brings it from the DRAM rate down to that; k=2 is memory-bound and
# shows the full benefit of blocking.
nrec, top = 8, 15
for k in (4, 2):
    records = [(unitary(k), [int(b) for b in rng.permutation(top)[:k]], [], []) for _ in range(nrec)]
    print(f"\nrun of {nrec} k={k} records, targets < {top}: ms per record")
    loop = lambda records=records: [_native.apply_matrix(sv, n, m, t, c, v) for m, t, c, v in records]
    ms = timeit(loop) / nrec
    record(f"k={k} apply_matrix loop", ms, kind="run_loop", k=k, nrec=nrec)
    print(f"{'apply_matrix loop':32s} {ms:7.2f} ms")
    for block_bits in (15, 16, 17):
        fn = lambda b=block_bits, records=records: _native.apply_run(sv, n, b, records)
        kib = (2 << block_bits) * 4 // 1024
        ms = timeit(fn) / nrec
        record(f"k={k} apply_run block_bits={block_bits}", ms, kind="run_blocked",
               k=k, nrec=nrec, block_bits=block_bits)
        print(f"{f'apply_run block_bits={block_bits} ({kib} KiB)':32s} {ms:7.2f} ms")

if args.json:
    with open(args.json, "w") as f:
        json.dump(results, f, indent=1)
    print(f"\nwrote {args.json}")
