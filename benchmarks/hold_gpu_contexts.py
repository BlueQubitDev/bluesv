"""Hold a CUDA context on every visible device for N seconds (default 300).

A client that keeps the devices open, so that a driver without persistence
mode (``nvidia-smi -pm 1`` needs root on this box) does not tear the GPUs
down and re-initialise them each time another process's last handle
closes -- the suspected source of the flat ~15 s per qsim multi-GPU call
seen in the M6d same-box sweep (probe_qsim_mgpu_call.py).
"""
import sys, time
import cupy as cp
n = cp.cuda.runtime.getDeviceCount()
held = []
for d in range(n):
    with cp.cuda.Device(d):
        held.append(cp.empty(1, cp.uint8)); cp.cuda.Device(d).synchronize()
print(f"holding contexts on {n} devices", flush=True)
time.sleep(float(sys.argv[1]) if len(sys.argv) > 1 else 300)
