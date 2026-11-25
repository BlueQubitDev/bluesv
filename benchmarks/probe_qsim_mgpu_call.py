"""Per-call latency of qsimcirq's cuStateVec backends on a small circuit:
gpu_mode=1 (single GPU) vs gpu_mode=2 (NGC multi-GPU on visible devices
0,1), three simulate_into_1d_array calls each, plus the host-memory and
CPU-affinity state of the process.  Written for the M6d anomaly where
every qsim-cusv 2-GPU call in the same-box sweep cost a flat ~15 s.

    CUDA_VISIBLE_DEVICES=2,3 PYTHONPATH=src:. python benchmarks/probe_qsim_mgpu_call.py [n] [depth]
"""
import os, sys, time, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
n = int(sys.argv[1]) if len(sys.argv) > 1 else 20
depth = int(sys.argv[2]) if len(sys.argv) > 2 else 10
print("affinity:", len(os.sched_getaffinity(0)), "cpus; nproc", os.cpu_count(), flush=True)
print(subprocess.run("grep -E 'MemTotal|MemFree|MemAvailable|Unevictable|Mlocked|HugePages_Total|Cached' /proc/meminfo; free -g | head -2; nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv", shell=True, capture_output=True, text=True).stdout, flush=True)
import randcirc_mem_bluesv_vs_qsim as harness
from randcirc_mem_bluesv_vs_qsim import build_random_circuit, capture_fd1
import qsimcirq
# PROBE_MODE=plain | cupy (harness _init_cuda on 2 devices first) | monitor
# (that plus the 1 ms cudaMemGetInfo poller) -- to find which harness
# component, if any, makes every qsim call pay the ~15 s first-call cost.
mode_env = os.environ.get("PROBE_MODE", "plain")
harness.NGPUS = 2
mon = None
if mode_env in ("cupy", "monitor"):
    harness._init_cuda()
    print("cupy contexts created on 2 devices", flush=True)
if mode_env == "monitor":
    mon = harness.DeviceMemoryPeak()
    mon.start()
    print("monitor started", flush=True)
print("PROBE_MODE", mode_env, flush=True)
circuit = build_random_circuit(n, depth)
for mode in (1, 2, 1, 2):
    sim = qsimcirq.QSimSimulator(qsimcirq.QSimOptions(disable_gpu=False, gpu_mode=mode, max_fused_gate_size=4, verbosity=2))
    ts = []
    for i in range(3):
        t0 = time.perf_counter()
        out, text = capture_fd1(lambda: sim.simulate_into_1d_array(circuit))
        ts.append(time.perf_counter() - t0)
        if i == 0 and mode == 2:
            print("  [verbosity output, first call]", text.strip()[:600].replace("\n", " | "), flush=True)
        del out
    print(f"gpu_mode={mode} n={n} d={depth}: per-call {[round(t, 3) for t in ts]} s", flush=True)
    del sim
if mon is not None:
    print("monitor peaks", mon.stop(), "error", mon.error)
