"""Figure for ADR 0005: AVX2 port vs AVX-512 CPU kernels (Xeon 8573C, 10 cores).

Reads the bench_native.py JSONs and e2e_results.jsonl in data/ (same layout as
compare.py) and writes docs/decisions/figures/0005-avx2-vs-avx512.png.

    python plot_0005.py
"""
import json, math, os, re
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "docs", "decisions", "figures", "0005-avx2-vs-avx512.png")

DTYPE, THREADS = "complex64", 20
L3_BYTES = 260 * 2**20
CLASSES = ["k1", "k2", "k4 mixed", "apply_run"]
COLOURS = {"k1": "#2a78d6", "k2": "#eb6834", "k4 mixed": "#1baf7a", "apply_run": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"


def load(label):
    rows = json.load(open(os.path.join(DATA, f"bench_{label}.json")))["rows"]
    return {(r["dtype"], r["n"], r["threads"], r["gate"]): r for r in rows}


def gate_class(name, n):                      # identical to compare.py
    if name.startswith("run"): return "apply_run"
    if "c=" in name: return "controlled"
    if name.startswith("k4"): return "k4 all-high" if f"({n-4}.." in name else "k4 mixed"
    if name.startswith("k2"): return "k2"
    return "k1"


def gmean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(sum(map(math.log, xs)) / len(xs)) if xs else float("nan")


def class_gbps(rows):
    """{class: {n: geomean GB/s over the gates of that class}} at DTYPE/THREADS."""
    out = {c: {} for c in CLASSES}
    ns = sorted({k[1] for k in rows if k[0] == DTYPE and k[2] == THREADS})
    for c in CLASSES:
        for n in ns:
            ks = [k for k in rows if k[0] == DTYPE and k[1] == n and k[2] == THREADS
                  and gate_class(k[3], n) == c]
            if ks:
                out[c][n] = gmean([rows[k]["gbps"] for k in ks])
    return out


def stream_inplace_band():
    """Range of the 20-thread in-place ('scale') medians in stream_results.txt."""
    vals = []
    for line in open(os.path.join(DATA, "stream_results.txt")):
        m = re.match(r"scale\s+threads=\s*(\d+)\s+GiB=\S+\s+median\s+\S+ s\s+([\d.]+) GB/s", line)
        if m and int(m.group(1)) == THREADS:
            vals.append(float(m.group(2)))
    return min(vals), max(vals)


def e2e():
    recs = [json.loads(l) for l in open(os.path.join(DATA, "e2e_results.jsonl")) if l.strip()]
    by = {(r["n"], r["depth"], r["dtype"], r["label"]): r["median_total_s"] for r in recs}
    cases = []
    for r in recs:
        c = (r["n"], r["depth"], r["dtype"])
        if c not in cases: cases.append(c)
    return cases, by


def main():
    a512, a2 = class_gbps(load("avx512")), class_gbps(load("avx2"))
    lo, hi = stream_inplace_band()
    cases, by = e2e()

    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.5,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(11, 4.2), dpi=150,
                                   gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.28})
    for ax in (axL, axR):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)

    # ---- left: bandwidth vs n ------------------------------------------------
    axL.axhspan(lo, hi, color="#9a9994", alpha=0.22, linewidth=0)
    n_l3 = math.log2(L3_BYTES / 8)               # 2^n * 8 B == 260 MiB
    axL.axvline(n_l3, color=INK2, linestyle=":", linewidth=1)
    for c in CLASSES:
        ns = sorted(a512[c])
        axL.plot(ns, [a512[c][n] for n in ns], "-", color=COLOURS[c], linewidth=2,
                 marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.8)
        ns2 = sorted(a2[c])
        axL.plot(ns2, [a2[c][n] for n in ns2], "--", color=COLOURS[c], linewidth=1.6,
                 marker="o", markersize=4, markeredgecolor="white", markeredgewidth=0.8)
    axL.set_xlabel("n (qubits), state = 2$^n$ × 8 B")
    axL.set_ylabel("effective bandwidth, read + write (GB/s)")
    axL.set_xticks(sorted(a512["k1"]))
    ymax = max(v for d in (a512, a2) for c in CLASSES for v in d[c].values())
    axL.set_ylim(0, ymax * 1.42)
    axL.text(n_l3 + 0.12, ymax * 1.02, "state > L3", color=INK2, fontsize=8, va="bottom")
    axL.set_title("Per-gate kernels, complex64, 20 threads", loc="left")
    handles = [Line2D([], [], color=COLOURS[c], linewidth=2, label=c) for c in CLASSES]
    handles += [Line2D([], [], color=INK2, linewidth=2, linestyle="-", label="AVX-512"),
                Line2D([], [], color=INK2, linewidth=1.6, linestyle="--", label="AVX2"),
                mpatches.Patch(color="#9a9994", alpha=0.35,
                               label="DRAM ceiling (STREAM, in-place)")]
    axL.legend(handles=handles, frameon=False, ncol=4, loc="upper left",
               handlelength=2.0, columnspacing=1.1, handletextpad=0.6)

    # ---- right: e2e wall-time ratio -----------------------------------------
    builds = [("avx512", "AVX-512", "#52514e"), ("avx2", "AVX2 HB=8", "#2a78d6"),
              ("avx2hb4", "AVX2 HB=4", "#1baf7a")]
    labels = [f"n={n} d={d}\n{'c64' if dt == 'complex64' else 'c128'}" for n, d, dt in cases]
    w = 0.26
    for i, (lab, name, col) in enumerate(builds):
        xs = [j + (i - 1) * (w + 0.02) for j in range(len(cases))]
        ratios = [by[c + (lab,)] / by[c + ("avx512",)] for c in cases]
        axR.bar(xs, ratios, width=w, color=col, label=name, linewidth=0)
        for x, r in zip(xs, ratios):
            axR.text(x, r + 0.03, f"{r:.2f}", ha="center", va="bottom", fontsize=8, color=INK)
    axR.axhline(1.0, color=INK2, linewidth=0.8)
    axR.set_xticks(range(len(cases)))
    axR.set_xticklabels(labels)
    axR.set_ylabel("wall time relative to AVX-512 (×)")
    axR.set_ylim(0, max(by[c + (l,)] / by[c + ("avx512",)] for c in cases for l, _, _ in builds) * 1.18)
    axR.set_title("End-to-end circuit, 20 threads (median of runs)", loc="left")
    axR.legend(frameon=False, loc="upper left", ncol=3, columnspacing=1.2, handlelength=1.2)

    fig.suptitle("bluesv CPU kernels on Xeon 8573C (10 cores): AVX2 port vs AVX-512",
                 fontsize=11, x=0.02, ha="left")
    fig.subplots_adjust(left=0.07, right=0.985, top=0.84, bottom=0.17)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)
    print(f"STREAM in-place band (scale, {THREADS} thr): {lo:.1f}-{hi:.1f} GB/s; L3 crossover n={n_l3:.2f}")
    for c in ("k4 mixed", "apply_run"):
        for n in (28, 30):
            print(f"{c:10s} n={n}: avx512 {a512[c][n]:.1f} GB/s  avx2 {a2[c][n]:.1f} GB/s")
    for c in cases:
        print(c, {l: round(by[c + (l,)] / by[c + ('avx512',)], 3) for l, _, _ in builds})


if __name__ == "__main__":
    main()
