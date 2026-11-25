"""End-to-end circuit timing through the production CPU path with a chosen
native module standing in for bluesv.cpu._native.

    python e2e_circuit.py --module $S/_native_avx2.cpython-311-....so --label avx2 \
        --n 28 --depth 20 --dtype complex64 --reps 3

Circuit: benchmarks.randcirc_mem_bluesv_vs_qsim.build_random_circuit (depth x
(U3 on every qubit + brickwork CZ)), lowered exactly as
benchmarks/randcirc_mem_cpu.py does (CirqRunner.compile conventions +
bluesv.fusion.fuse at cap 4), then CpuStateVec.initialize_state_vector +
apply_records (schedule_runs -> _native.apply_run for low records, full
apply_matrix passes otherwise).  Wall time per circuit = init + apply.
Appends one JSON line per invocation to <script dir>/e2e_results.jsonl.
"""
import argparse, importlib.util, json, os, sys, sysconfig, time
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = "/path/to/bluesv"
sys.path.insert(0, REPO)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--module", required=True)
ap.add_argument("--label", required=True)
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--dtype", default="complex64", choices=["complex64", "complex128"])
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--threads", type=int, default=None)
ap.add_argument("--out", default=os.path.join(HERE, "e2e_results.jsonl"))
args = ap.parse_args()

# --- inject the chosen extension as bluesv.cpu._native before bluesv.cpu is imported
name = os.path.basename(args.module).split(".")[0]
spec = importlib.util.spec_from_file_location(name, args.module)
mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
sys.modules["bluesv.cpu._native"] = mod
from bluesv.cpu import engine  # noqa: E402
assert engine.NATIVE is mod, "swap failed"
from bluesv.cpu import CpuStateVec  # noqa: E402
from bluesv import ref  # noqa: E402
from bluesv.fusion import fuse  # noqa: E402
import numpy as np  # noqa: E402
import cirq  # noqa: E402
from benchmarks.randcirc_mem_bluesv_vs_qsim import build_random_circuit  # noqa: E402

if args.threads:
    mod.set_num_threads(args.threads)
threads = mod.num_threads()
np_dtype = np.dtype(args.dtype)
FUSION_MAX_QUBITS = 4

t0 = time.perf_counter()
circuit = build_random_circuit(args.n, args.depth)
qubits = sorted(circuit.all_qubits())
qmap = {q: int(q.x) for q in qubits}
ops = []
for op in circuit.all_operations():
    u = np.ascontiguousarray(cirq.unitary(op), dtype=np_dtype)
    ops.append((u.reshape(-1), [qmap[q] for q in reversed(op.qubits)], [], []))
nraw = len(ops)
records = fuse(ops, args.n, FUSION_MAX_QUBITS, dtype=np_dtype)
compile_s = time.perf_counter() - t0

# how apply_records will split the fused records (for the report only)
block_bits = min(engine.default_block_bits(np_dtype), args.n)
low_bits = engine._NATIVE_LOW_BITS[np_dtype]
is_low = [1 <= len(t) <= 4 and max(list(t) + list(c)) < block_bits for _, t, c, _ in records]
kinds = {}
for rec, lo in zip(records, is_low):
    key = ("low" if lo else "high", len(rec[1]))
    kinds[key] = kinds.get(key, 0) + 1
n_low = sum(is_low); n_high = len(records) - n_low

eng = CpuStateVec()
sv = np.empty(1 << args.n, dtype=np_dtype)
times = []
for r in range(args.reps):
    t0 = time.perf_counter()
    eng.initialize_state_vector(sv, args.n, ref.StateVectorType.ZERO)
    t1 = time.perf_counter()
    eng.apply_records(sv, args.n, records)
    t2 = time.perf_counter()
    times.append(dict(total_s=t2 - t0, init_s=t1 - t0, apply_s=t2 - t1))
    print(f"[{args.label}] n={args.n} d={args.depth} {args.dtype} thr={threads} rep{r}: "
          f"total {t2 - t0:.3f} s (init {t1 - t0:.3f}, apply {t2 - t1:.3f})", flush=True)
norm = float(np.sqrt(sum(float(np.vdot(sv[i:i + (1 << 24)], sv[i:i + (1 << 24)]).real)
                         for i in range(0, sv.size, 1 << 24))))
row = dict(label=args.label, module=args.module, n=args.n, depth=args.depth, dtype=args.dtype,
           threads=threads, n_raw_ops=nraw, n_fused=len(records), n_low=n_low, n_high=n_high,
           kinds={f"{k[0]}_k{k[1]}": v for k, v in sorted(kinds.items())},
           block_bits=block_bits, compile_s=compile_s, times=times,
           median_total_s=float(np.median([t["total_s"] for t in times])),
           min_total_s=float(min(t["total_s"] for t in times)),
           median_apply_s=float(np.median([t["apply_s"] for t in times])),
           norm=norm, sv_sum_re=float(sv[:1 << 20].sum().real))
print(f"[{args.label}] n={args.n} d={args.depth} {args.dtype}: raw ops {nraw} -> {len(records)} fused "
      f"({n_low} low/blocked <{block_bits}, {n_high} full passes) kinds={row['kinds']} "
      f"median total {row['median_total_s']:.3f} s, norm {norm:.6f}", flush=True)
with open(args.out, "a") as f:
    f.write(json.dumps(row) + "\n")
