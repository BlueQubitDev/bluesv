"""Largest single cudaHostAlloc the box allows (the VM measured caps it at 2 GiB)."""
import cupy as cp
rt = cp.cuda.runtime
lo, hi = 2 * 2**30, 3 * 2**30
while hi - lo > 16 * 2**20:
    mid = (lo + hi) // 2
    try:
        p = rt.hostAlloc(mid, 0); rt.freeHost(p); lo = mid
    except Exception:
        hi = mid
print(f"largest single cudaHostAlloc: {lo / 2**30:.3f} GiB (fails at {hi / 2**30:.3f} GiB)", flush=True)
