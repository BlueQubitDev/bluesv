"""End-to-end circuit timing of qsim (qsimcirq) with a chosen SIMD kernel, the
qsim counterpart of e2e_circuit.py (same circuit, same points, same box).

    python e2e_qsim.py --kernel avx2 --fused 4 --n 28 --depth 20 --reps 3 --threads 20

qsimcirq picks its kernel (qsim_avx512 / qsim_avx2 / qsim_sse / qsim_basic) once
at package import from qsim_decide.detect_instructions() (0=avx512, 1=avx2).
There is no runtime switch, so --kernel avx2 stubs that module *before* the
import; one kernel per process, one invocation per point.  The chosen kernel is
asserted from qsimcirq.qsim.__name__ and recorded in the row.

Circuit: benchmarks.randcirc_mem_bluesv_vs_qsim.build_random_circuit(n, depth)
(depth x (U3 on every qubit + brickwork CZ), seed 1234), the same object
e2e_circuit.py lowers for bluesv.  qsim gets the cirq.Circuit directly:
QSimSimulator(QSimOptions(max_fused_gate_size=F, cpu_threads=T))
.simulate_into_1d_array(circuit), which is what benchmarks/randcirc_mem_cpu.py
run_qsim_cpu does (qsim CPU is float32/complex64 only).  Wall time per rep is
the whole simulate_into_1d_array call: cirq->qsim translation, qsim's own
fusion at cap F, state allocation and the gate passes.  bluesv's e2e number
excludes its compile (unitary extraction + fuse) but includes state init.
The translation cost is reported separately (translate_s) so it can be
subtracted if wanted; it is tens of ms at these sizes.

A warm-up at n=16 runs in-process first so import and one-time costs stay out
of the timed reps.  All reps are recorded, plus median and min.  At n <= 24
the row also carries psi[0..3] and sum|psi|^2 for cross-checks, and
--save-state <path.npy> writes the final state for a direct comparison.
Appends one JSON line per invocation to --out (default data/e2e_qsim.jsonl).
"""
import argparse, json, os, sys, time, types

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, REPO)

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--kernel", required=True, choices=["avx512", "avx2"])
ap.add_argument("--fused", type=int, required=True, choices=[2, 3, 4, 5, 6])
ap.add_argument("--n", type=int, required=True)
ap.add_argument("--depth", type=int, required=True)
ap.add_argument("--reps", type=int, default=3)
ap.add_argument("--threads", type=int, default=20)
ap.add_argument("--label", default=None, help="default qsim_<kernel>_f<fused>")
ap.add_argument("--save-state", default=None, help="write the final state (complex64) to this .npy")
ap.add_argument("--out", default=os.path.join(HERE, "data", "e2e_qsim.jsonl"))
args = ap.parse_args()
label = args.label or f"qsim_{args.kernel}_f{args.fused}"

# --- pick the kernel before qsimcirq is imported (import-time decision) -------
if args.kernel == "avx2":
    stub = types.ModuleType("qsimcirq.qsim_decide")
    stub.detect_instructions = lambda: 1      # 0=avx512 1=avx2 2=sse else basic
    stub.detect_gpu = lambda: -1
    stub.detect_custatevec = lambda: -1
    sys.modules["qsimcirq.qsim_decide"] = stub
import numpy as np  # noqa: E402
import cirq  # noqa: E402
import qsimcirq  # noqa: E402
import qsimcirq.qsim_simulator as _qs  # noqa: E402
from benchmarks.randcirc_mem_bluesv_vs_qsim import build_random_circuit  # noqa: E402

module_name = qsimcirq.qsim.__name__
assert module_name.endswith(f"qsim_{args.kernel}"), f"wanted qsim_{args.kernel}, got {module_name}"
assert _qs.qsim.__name__ == module_name, f"simulator module sees {_qs.qsim.__name__}"
print(f"[{label}] qsimcirq {qsimcirq.__version__} kernel {module_name} ({qsimcirq.qsim.__file__})", flush=True)

opts = qsimcirq.QSimOptions(max_fused_gate_size=args.fused, cpu_threads=args.threads)
sim = qsimcirq.QSimSimulator(opts)

# --- warm-up in-process (n=16), not recorded ----------------------------------
wc = build_random_circuit(16, args.depth)
t0 = time.perf_counter()
sim.simulate_into_1d_array(wc)
print(f"[{label}] warm-up n=16 d={args.depth}: {time.perf_counter() - t0:.3f} s", flush=True)
del wc

# --- the measured circuit ------------------------------------------------------
t0 = time.perf_counter()
circuit = build_random_circuit(args.n, args.depth)
build_s = time.perf_counter() - t0
n_ops = sum(1 for _ in circuit.all_operations())

# Translate once up front (cirq -> qsim gate list).  QSimSimulator memoizes the
# translation per circuit, so the timed reps below then exclude it, the way
# e2e_circuit.py excludes bluesv's compile.  Best effort: if the private API
# drifts, rep0 simply includes the translation and the others do not.
translate_s = None
try:
    order = cirq.QubitOrder.as_qubit_order(cirq.QubitOrder.DEFAULT).order_for(circuit.all_qubits())
    t0 = time.perf_counter()
    sim._translate_circuit(qsimcirq.QSimCircuit(circuit), "translate_cirq_to_qsim", order)
    translate_s = time.perf_counter() - t0
except Exception as e:  # signature drift across qsimcirq versions: not fatal
    print(f"[{label}] translate timing skipped: {e!r}", flush=True)

reps_s = []
psi = None
for r in range(args.reps):
    t0 = time.perf_counter()
    out = sim.simulate_into_1d_array(circuit)
    dt = time.perf_counter() - t0
    reps_s.append(dt)
    print(f"[{label}] n={args.n} d={args.depth} thr={args.threads} rep{r}: {dt:.3f} s", flush=True)
    sv = np.asarray(out[1])
    if psi is None:
        psi = sv                     # keep the first; later reps' buffers are freed
    else:
        del sv
    del out

norm = float(np.sqrt(sum(float(np.vdot(psi[i:i + (1 << 24)], psi[i:i + (1 << 24)]).real)
                         for i in range(0, psi.size, 1 << 24))))
row = dict(label=label, kernel=args.kernel, module_name=module_name, fused=args.fused,
           n=args.n, depth=args.depth, threads=args.threads, dtype="complex64",
           n_raw_ops=n_ops, build_s=build_s, translate_s=translate_s,
           reps_s=reps_s, median_s=float(np.median(reps_s)), min_s=float(min(reps_s)),
           norm=norm, qsimcirq_version=qsimcirq.__version__)
if args.n <= 24:
    row["sum_abs2"] = float(np.sum(np.abs(psi.astype(np.complex128)) ** 2))
    row["psi_0_3"] = [[float(z.real), float(z.imag)] for z in psi[:4]]
if args.save_state:
    np.save(args.save_state, psi)
    row["state_path"] = args.save_state
print(f"[{label}] n={args.n} d={args.depth}: {n_ops} ops, translate {translate_s}, "
      f"median {row['median_s']:.3f} s, min {row['min_s']:.3f} s, norm {norm:.6f}", flush=True)
os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
with open(args.out, "a") as f:
    f.write(json.dumps(row) + "\n")
