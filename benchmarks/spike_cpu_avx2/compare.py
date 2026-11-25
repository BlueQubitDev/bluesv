"""Compare bench_native.py JSONs: AVX-512 build vs AVX2 (and AVX2 HB_MAX=4).

Prints, per dtype / n / gate: median time of each build, the ratio
AVX2 / AVX-512 (>1 means AVX2 slower) and the achieved GB/s of each; then the
same for the thread-scaling runs (n=28, n=30, threads 1..20), and a per-gate-
class geometric-mean summary for n >= 28 at 20 threads.

    python compare.py > compare.txt
"""
import json, math, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))

def load(label):
    p = os.path.join(HERE, f"bench_{label}.json")
    if not os.path.exists(p):
        return {}
    rows = json.load(open(p))["rows"]
    return {(r["dtype"], r["n"], r["threads"], r["gate"]): r for r in rows}

def gate_class(name, n):
    if name.startswith("run"): return "apply_run"
    if "c=" in name: return "controlled"
    if name.startswith("k4"): return "k4 all-high" if f"({n-4}.." in name else "k4 mixed"
    if name.startswith("k2"): return "k2"
    return "k1"

def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")

def table(title, base, others, keys):
    """keys: ordered list of (dtype, n, threads, gate) present in base."""
    names = list(others)
    print(f"\n=== {title} ===")
    print("ratio = other / avx512 median time (>1: other slower); GB/s = bytes touched / median")
    hdr = f"{'dtype':10s} {'n':>2} {'thr':>3} {'gate':28s} {'a512 s':>9} {'a512GB/s':>8}"
    for nm in names:
        hdr += f" {nm+' s':>9} {nm+'GB/s':>9} {'ratio':>6}"
    print(hdr)
    last = None
    for k in keys:
        b = base[k]
        if (k[0], k[1], k[2]) != last:
            last = (k[0], k[1], k[2]); print()
        line = f"{k[0]:10s} {k[1]:2d} {k[2]:3d} {k[3]:28s} {b['median_s']:9.4f} {b['gbps']:8.1f}"
        for nm in names:
            o = others[nm].get(k)
            if o is None:
                line += f" {'-':>9} {'-':>9} {'-':>6}"
            else:
                line += f" {o['median_s']:9.4f} {o['gbps']:9.1f} {o['median_s']/b['median_s']:6.2f}"
        print(line)

def summary(base, others, dtype, ns, thr):
    names = list(others)
    classes = ["k1", "k2", "k4 mixed", "k4 all-high", "controlled", "apply_run"]
    print(f"\n--- geomean ratio per gate class, {dtype}, n in {ns}, {thr} threads ---")
    print(f"{'class':12s} {'a512 GB/s':>10}" + "".join(f" {nm+' GB/s':>12} {nm+' ratio':>12}" for nm in names))
    for c in classes:
        ks = [k for k in base if k[0] == dtype and k[1] in ns and k[2] == thr and gate_class(k[3], k[1]) == c]
        if not ks: continue
        line = f"{c:12s} {gmean([base[k]['gbps'] for k in ks]):10.1f}"
        for nm in names:
            o = others[nm]
            ks2 = [k for k in ks if k in o]
            line += f" {gmean([o[k]['gbps'] for k in ks2]):12.1f} {gmean([o[k]['median_s']/base[k]['median_s'] for k in ks2]):12.2f}"
        print(line)

def main():
    # sweeps (20 threads)
    sw512 = {**load("avx512"), **load("avx512_c128")}
    sw2 = {**load("avx2"), **load("avx2_c128")}
    swhb4 = {**load("avx2hb4"), **load("avx2hb4_c128")}
    keys = sorted(sw512, key=lambda k: (k[0], k[1], k[2], list(sw512).index(k)))
    # keep file order within (dtype, n, thr)
    order = {k: i for i, k in enumerate(sw512)}
    keys = sorted(sw512, key=lambda k: (k[0] != "complex64", k[1], k[2], order[k]))
    table("sweep at 20 threads (n = 20..30)", sw512, {"avx2": sw2, "hb4": swhb4}, keys)
    for dt in ("complex64", "complex128"):
        summary(sw512, {"avx2": sw2, "hb4": swhb4}, dt, (28, 29, 30), 20)
        summary(sw512, {"avx2": sw2, "hb4": swhb4}, dt, (20, 22, 24), 20)
    # scaling
    for n in (28, 30):
        b = load(f"avx512_scaling_n{n}")
        if not b: continue
        o = {"avx2": load(f"avx2_scaling_n{n}"), "hb4": load(f"avx2hb4_scaling_n{n}")}
        o = {k: v for k, v in o.items() if v}
        order = {k: i for i, k in enumerate(b)}
        keys = sorted(b, key=lambda k: (k[2], order[k]))
        table(f"thread scaling at n={n}, complex64", b, o, keys)
        for thr in sorted(set(k[2] for k in b)):
            summary(b, o, "complex64", (n,), thr)

if __name__ == "__main__":
    main()
