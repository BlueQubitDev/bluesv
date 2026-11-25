"""Cross-socket host memcpy bandwidth (node 0 -> node 2) with N threads."""
import os, time, ctypes, threading
import numpy as np
GIB = 2**30
N = 2 * GIB
def cpus(node):
    spec = open(f"/sys/devices/system/node/node{node}/cpulist").read().strip()
    out = set()
    for part in spec.split(","):
        lo, _, hi = part.partition("-"); out.update(range(int(lo), int(hi or lo) + 1))
    return out
def alloc_on(node):
    os.sched_setaffinity(0, cpus(node))
    a = np.empty(N, dtype=np.uint8); a[::4096] = 1   # first-touch on node
    return a
src = alloc_on(0); dst = alloc_on(2)
libc = ctypes.CDLL("libc.so.6")
libc.memcpy.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t]
libc.memcpy.restype = ctypes.c_void_p
for run_node in (0, 2):
    for nthreads in (1, 4, 8, 16, 24):
        os.sched_setaffinity(0, cpus(run_node))
        step = N // nthreads
        def work(i):
            libc.memcpy(dst.ctypes.data + i * step, src.ctypes.data + i * step, step)
        best = 1e9
        for _ in range(3):
            ts = [threading.Thread(target=work, args=(i,)) for i in range(nthreads)]
            t0 = time.perf_counter()
            for t in ts: t.start()
            for t in ts: t.join()
            best = min(best, time.perf_counter() - t0)
        print(f"node0->node2 memcpy, threads on node {run_node}, {nthreads:2d} threads: "
              f"{N / best / 1e9:6.1f} GB/s", flush=True)
