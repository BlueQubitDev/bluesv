"""Ratios for the like-for-like bluesv vs qsim comparison at equal ISA width.

Reads data/e2e_qsim.jsonl (e2e_qsim.py rows: qsim kernel x max_fused_gate_size)
and data/e2e_results_qsimcmp.jsonl (e2e_circuit.py rows: bluesv AVX-512, AVX2
HB=8, AVX2 HB=4), all complex64, same box, same day, and writes
data/compare_qsim.txt (also printed).  Ratios use the median wall time per
config; per point and geometric mean over the points.

    python compare_qsim.py
"""
import json, math, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(DATA, "compare_qsim.txt")


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def gmean(xs):
    return math.exp(sum(map(math.log, xs)) / len(xs))


def main():
    q = rows(os.path.join(DATA, "e2e_qsim.jsonl"))
    b = [r for r in rows(os.path.join(DATA, "e2e_results_qsimcmp.jsonl")) if r["dtype"] == "complex64"]
    # last row wins if a point was rerun
    qt = {(r["n"], r["depth"], r["kernel"], r["fused"]): r for r in q}
    bt = {(r["n"], r["depth"], r["label"]): r for r in b}
    points = []
    for r in b:
        p = (r["n"], r["depth"])
        if p not in points and all((p + (k, f)) in qt for k in ("avx512", "avx2") for f in (2, 4)) \
                and all((p + (l,)) in bt for l in ("avx512", "avx2", "avx2hb4")):
            points.append(p)
    points.sort()
    lines = []
    P = lines.append
    P("bluesv vs qsim at equal ISA width -- end-to-end random circuit (build_random_circuit, seed 1234),")
    P("complex64, 20 threads, median of the recorded reps.  qsim: QSimSimulator(QSimOptions(")
    P("max_fused_gate_size=F, cpu_threads=20)).simulate_into_1d_array, kernel forced per process.")
    P("bluesv: e2e_circuit.py (fuse cap 4, CpuStateVec.apply_records), init + apply.")
    kernels = sorted({(r["kernel"], r["module_name"]) for r in q})
    P("qsim kernels measured: " + ", ".join(f"{k} -> {m}" for k, m in kernels)
      + f"; qsimcirq {q[0].get('qsimcirq_version')}")
    P(f"points (n, depth) with every config present: {points}")
    P("")
    P("Median wall time per config (s), then min in brackets:")
    for p in points:
        n, d = p
        parts = []
        for k in ("avx512", "avx2"):
            for f in (4, 2):
                r = qt[p + (k, f)]
                parts.append(f"qsim-{k}-f{f} {r['median_s']:.3f} [{r['min_s']:.3f}]")
        for l, name in (("avx512", "bluesv-avx512"), ("avx2", "bluesv-avx2hb8"), ("avx2hb4", "bluesv-avx2hb4")):
            r = bt[p + (l,)]
            parts.append(f"{name} {r['median_total_s']:.3f} [{r['min_total_s']:.3f}]")
        P(f"  n={n} d={d}: " + "; ".join(parts))
    P("")

    def Q(p, k, f): return qt[p + (k, f)]["median_s"]
    def Qbest(p, k): return min(Q(p, k, 2), Q(p, k, 4))
    def B(p, l): return bt[p + (l,)]["median_total_s"]

    ratios = [
        ("bluesv-AVX2(HB4) / qsim-AVX2(f4)", lambda p: B(p, "avx2hb4") / Q(p, "avx2", 4)),
        ("bluesv-AVX2(HB4) / qsim-AVX2(f2)", lambda p: B(p, "avx2hb4") / Q(p, "avx2", 2)),
        ("bluesv-AVX2(HB4) / qsim-AVX2(best of f2,f4)", lambda p: B(p, "avx2hb4") / Qbest(p, "avx2")),
        ("bluesv-AVX2(HB8) / qsim-AVX2(f4)", lambda p: B(p, "avx2") / Q(p, "avx2", 4)),
        ("bluesv-AVX2(HB8) / qsim-AVX2(f2)", lambda p: B(p, "avx2") / Q(p, "avx2", 2)),
        ("bluesv-AVX2(HB8) / qsim-AVX2(best of f2,f4)", lambda p: B(p, "avx2") / Qbest(p, "avx2")),
        ("bluesv-AVX512 / qsim-AVX512(f4)", lambda p: B(p, "avx512") / Q(p, "avx512", 4)),
        ("bluesv-AVX512 / qsim-AVX512(f2)", lambda p: B(p, "avx512") / Q(p, "avx512", 2)),
        ("bluesv-AVX512 / qsim-AVX512(best of f2,f4)", lambda p: B(p, "avx512") / Qbest(p, "avx512")),
        ("qsim-AVX2 / qsim-AVX512 at f4 (qsim's own width penalty)", lambda p: Q(p, "avx2", 4) / Q(p, "avx512", 4)),
        ("qsim-AVX2 / qsim-AVX512 at f2 (qsim's own width penalty)", lambda p: Q(p, "avx2", 2) / Q(p, "avx512", 2)),
        ("qsim-AVX2(best) / qsim-AVX512(best)", lambda p: Qbest(p, "avx2") / Qbest(p, "avx512")),
        ("bluesv-AVX2(HB8) / bluesv-AVX512 (ADR 0005 figure)", lambda p: B(p, "avx2") / B(p, "avx512")),
        ("bluesv-AVX2(HB4) / bluesv-AVX512 (ADR 0005 figure)", lambda p: B(p, "avx2hb4") / B(p, "avx512")),
        ("qsim f2 / f4 at AVX-512", lambda p: Q(p, "avx512", 2) / Q(p, "avx512", 4)),
        ("qsim f2 / f4 at AVX2", lambda p: Q(p, "avx2", 2) / Q(p, "avx2", 4)),
    ]
    P("Ratios (>1 means the first is slower); per point, then geometric mean over the points:")
    for name, fn in ratios:
        vals = [fn(p) for p in points]
        per = ", ".join(f"n={p[0]} d={p[1]}: {v:.2f}" for p, v in zip(points, vals))
        P(f"  {name}: {per}; gmean {gmean(vals):.2f}")
    P("")
    P("Rep-to-rep spread (max/min of the recorded reps), to judge the medians:")
    for p in points:
        parts = []
        for k in ("avx512", "avx2"):
            for f in (4, 2):
                t = qt[p + (k, f)]["reps_s"]; parts.append(f"qsim-{k}-f{f} {max(t) / min(t):.2f}")
        for l in ("avx512", "avx2", "avx2hb4"):
            t = [x["total_s"] for x in bt[p + (l,)]["times"]]; parts.append(f"bluesv-{l} {max(t) / min(t):.2f}")
        P(f"  n={p[0]} d={p[1]}: " + "; ".join(parts))
    P("")
    P("State norms (float32 drift is the same in both simulators if their rounding paths agree):")
    for p in points:
        P(f"  n={p[0]} d={p[1]}: " + "; ".join(
            [f"qsim-{k}-f{f} {qt[p + (k, f)]['norm']:.6f}" for k in ("avx512", "avx2") for f in (4, 2)]
            + [f"bluesv-{l} {bt[p + (l,)]['norm']:.6f}" for l in ("avx512", "avx2", "avx2hb4")]))
    text = "\n".join(lines) + "\n"
    open(OUT, "w").write(text)
    sys.stdout.write(text)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
