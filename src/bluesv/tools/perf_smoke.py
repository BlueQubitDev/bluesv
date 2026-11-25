"""Quick effective-bandwidth smoke test for ``bluesv.gpu``.

Not a benchmark -- no L2 flushing, no sweep, no comparison harness (that is
milestone M3 and the ``nv-quantum-benchmarks`` shim).  This just answers "are
we in striking distance of the machine's peak?" after a kernel change.

Effective bytes moved are counted the way the NVIDIA benchmark does:
``2^(n - n_controls) * 2 * itemsize`` -- every touched amplitude is read once
and written once, and controls really do shrink the touched volume.

Usage::

    python -m bluesv.tools.perf_smoke                 # 28 qubits, C64, k=1..4
    python -m bluesv.tools.perf_smoke --n 30 --dtype complex128 --targets 1 2
"""

from __future__ import annotations

import argparse

import numpy as np

import cupy as cp

from bluesv import gpu
from bluesv.ref.enums import ComputeType, MatrixLayout

#: A100 80GB PCIe HBM2e peak; used only to print a % of peak.
DEFAULT_PEAK_GBPS = 1935.0


def random_unitary(rng, dim, dtype):
    a = rng.normal(size=(dim, dim)) + 1j * rng.normal(size=(dim, dim))
    q, r = np.linalg.qr(a)
    q = q * (np.diag(r) / np.abs(np.diag(r)))
    return np.ascontiguousarray(q).astype(dtype)


def time_apply_matrix(handle, d, n, dtype, n_targets, n_controls, targets_low,
                      repeats, warmup=3):
    rng = np.random.default_rng(1234 + n_targets)
    u = random_unitary(rng, 1 << n_targets, dtype)
    ct = int(ComputeType.COMPUTE_32F if np.dtype(dtype) == np.complex64
             else ComputeType.COMPUTE_64F)
    cd = 4 if np.dtype(dtype) == np.complex64 else 5
    if targets_low:
        targets = list(range(n_targets))
        controls = list(range(n_targets, n_targets + n_controls))
    else:
        top = n - 1
        targets = [top - i for i in range(n_targets)]
        controls = [top - n_targets - i for i in range(n_controls)]

    def launch():
        gpu.apply_matrix(handle, d.data.ptr, cd, n, u, cd,
                         int(MatrixLayout.ROW), 0, targets, n_targets,
                         controls, [1] * n_controls, n_controls, ct)

    for _ in range(warmup):
        launch()
    cp.cuda.Stream.null.synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(repeats):
        launch()
    stop.record()
    stop.synchronize()
    ms = cp.cuda.get_elapsed_time(start, stop) / repeats
    itemsize = np.dtype(dtype).itemsize
    gb = (1 << (n - n_controls)) * 2 * itemsize / 1e9
    return ms, gb / (ms * 1e-3)


def time_diagonal(handle, d, n, dtype, n_targets, repeats, warmup=3):
    """The generalized-permutation diagonal fast path (elementwise multiply)."""
    rng = np.random.default_rng(99 + n_targets)
    dim = 1 << n_targets
    diag = np.exp(1j * rng.uniform(0, 2 * np.pi, size=dim)).astype(dtype)
    cd = 4 if np.dtype(dtype) == np.complex64 else 5
    targets = [n - 1 - i for i in range(n_targets)]

    def launch():
        gpu.apply_generalized_permutation_matrix(
            handle, d.data.ptr, cd, n, None, diag, cd, 0, targets, n_targets,
            [], [], 0)

    for _ in range(warmup):
        launch()
    cp.cuda.Stream.null.synchronize()
    start, stop = cp.cuda.Event(), cp.cuda.Event()
    start.record()
    for _ in range(repeats):
        launch()
    stop.record()
    stop.synchronize()
    ms = cp.cuda.get_elapsed_time(start, stop) / repeats
    gb = (1 << n) * 2 * np.dtype(dtype).itemsize / 1e9
    return ms, gb / (ms * 1e-3)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--n", type=int, default=28, help="number of index bits")
    p.add_argument("--dtype", default="complex64",
                   choices=["complex64", "complex128"])
    p.add_argument("--targets", type=int, nargs="+", default=[1, 2, 3, 4])
    p.add_argument("--controls", type=int, nargs="+", default=[0, 1])
    p.add_argument("--repeats", type=int, default=20)
    p.add_argument("--peak", type=float, default=DEFAULT_PEAK_GBPS,
                   help="peak memory bandwidth in GB/s, for the %% column")
    args = p.parse_args(argv)

    dtype = np.dtype(args.dtype)
    n = args.n
    dev = cp.cuda.Device()
    name = cp.cuda.runtime.getDeviceProperties(dev.id)["name"].decode()
    nbytes = (1 << n) * dtype.itemsize
    print(f"device      : {name}")
    print(f"state vector: n={n} ({dtype.name}, {nbytes / 2**30:.2f} GiB)")
    print(f"bluesv.gpu  : version {gpu.get_version()}, "
          f"default workspace {gpu.DEFAULT_WORKSPACE_SIZE / 2**20:.0f} MiB")
    print()

    d = cp.zeros(1 << n, dtype=dtype)
    d[0] = 1
    handle = gpu.create()
    try:
        header = (f"{'k':>2} {'ctrl':>4} {'targets':>8} {'ms':>9} "
                  f"{'GB/s':>9} {'% peak':>7}")
        print(header)
        print("-" * len(header))
        for low in (False, True):
            for k in args.targets:
                for nc in args.controls:
                    if k + nc > n:
                        continue
                    ms, gbps = time_apply_matrix(handle, d, n, dtype, k, nc,
                                                 low, args.repeats)
                    where = "low" if low else "high"
                    print(f"{k:>2} {nc:>4} {where:>8} {ms:>9.3f} "
                          f"{gbps:>9.1f} {100 * gbps / args.peak:>6.1f}%")
            print()
        print("apply_generalized_permutation_matrix, diagonal-only fast path")
        print(header)
        print("-" * len(header))
        for k in args.targets:
            ms, gbps = time_diagonal(handle, d, n, dtype, k, args.repeats)
            print(f"{k:>2} {0:>4} {'high':>8} {ms:>9.3f} "
                  f"{gbps:>9.1f} {100 * gbps / args.peak:>6.1f}%")
    finally:
        gpu.destroy(handle)


if __name__ == "__main__":
    main()
