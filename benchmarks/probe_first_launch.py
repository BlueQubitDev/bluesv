"""Where does the ~68 s first-kernel-launch cost on the 4xA100 box go?"""
import time, numpy as np, cupy as cp
t0 = time.perf_counter()
from bluesv.gpu import _module
print(f"import {time.perf_counter() - t0:.2f} s", flush=True)
t0 = time.perf_counter(); m = _module.module(); print(f"RawModule() {time.perf_counter() - t0:.2f} s", flush=True)
t0 = time.perf_counter(); f = m.get_function("mdsib_swap<float>"); print(f"get_function {time.perf_counter() - t0:.2f} s", flush=True)
for dev in (0, 1):
    with cp.cuda.Device(dev):
        a = cp.zeros(1 << 20, np.complex64); b = cp.zeros(1 << 20, np.complex64)
        t0 = time.perf_counter()
        f((64,), (256,), (np.uint64(a.data.ptr), np.uint64(b.data.ptr), np.int32(19), np.int64(0), np.int64(1 << 19), np.int64(0), np.int64(0), np.int32(1), np.int32(1)))
        cp.cuda.runtime.deviceSynchronize()
        print(f"first launch on device {dev}: {time.perf_counter() - t0:.2f} s", flush=True)
