"""Figure for ADR 0005, like-for-like panel: bluesv vs qsim at equal ISA width.

Reads data/e2e_qsim.jsonl and data/e2e_results_qsimcmp.jsonl (see
compare_qsim.py for the protocol) and writes
docs/decisions/figures/0005-avx2-vs-qsim.png.

    python plot_0005_qsim.py
"""
import json, os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(REPO, "docs", "decisions", "figures", "0005-avx2-vs-qsim.png")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e6e5e1"

# (key, legend name, colour, width family); fixed order and fixed colours
CONFIGS = [
    (("qsim", "avx512", 4), "qsim AVX-512, fused cap 4", "#2a78d6", "avx512"),
    (("bluesv", "avx512"), "bluesv AVX-512 (HB=8)", "#eb6834", "avx512"),
    (("qsim", "avx2", 4), "qsim AVX2, fused cap 4", "#1baf7a", "avx2"),
    (("qsim", "avx2", 2), "qsim AVX2, fused cap 2 (qsim default)", "#eda100", "avx2"),
    (("bluesv", "avx2hb4"), "bluesv AVX2, HB=4", "#e87ba4", "avx2"),
    (("bluesv", "avx2"), "bluesv AVX2, HB=8", "#008300", "avx2"),
]


def rows(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def load():
    q = rows(os.path.join(DATA, "e2e_qsim.jsonl"))
    b = [r for r in rows(os.path.join(DATA, "e2e_results_qsimcmp.jsonl")) if r["dtype"] == "complex64"]
    t = {}
    for r in q:
        t[(r["n"], r["depth"], "qsim", r["kernel"], r["fused"])] = r["median_s"]
    for r in b:
        t[(r["n"], r["depth"], "bluesv", r["label"])] = r["median_total_s"]
    points = sorted({(r["n"], r["depth"]) for r in b if all((r["n"], r["depth"]) + c[0] in t for c in CONFIGS)})
    return points, t


def main():
    points, t = load()
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
                         "xtick.labelsize": 9, "ytick.labelsize": 9, "legend.fontsize": 8.2,
                         "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                         "ytick.color": INK2, "text.color": INK})
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(12, 4.6), dpi=150,
                                   gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.22})
    for ax in (axL, axR):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    labels = [f"n={n} d={d}" for n, d in points]
    nc = len(CONFIGS); w = 0.8 / nc; gap = 0.012

    # ---- (a) wall time, log y ---------------------------------------------------
    for i, (key, name, col, fam) in enumerate(CONFIGS):
        xs = [j + (i - (nc - 1) / 2) * w for j in range(len(points))]
        ys = [t[p + key] for p in points]
        axL.bar(xs, ys, width=w - gap, color=col, linewidth=0, label=name)
        for x, y in zip(xs, ys):
            axL.text(x, y * 1.06, f"{y:.2f}" if y < 10 else f"{y:.1f}", ha="center", va="bottom",
                     fontsize=6.4, color=INK, rotation=90)
    axL.set_yscale("log")
    axL.set_xticks(range(len(points))); axL.set_xticklabels(labels)
    axL.set_ylabel("wall time per circuit (s), median of reps, log scale")
    ymax = max(t[p + c[0]] for p in points for c in CONFIGS)
    axL.set_ylim(top=ymax * 3.2)
    axL.set_title("(a) End-to-end wall time, complex64, 20 threads", loc="left")
    axL.legend(frameon=False, loc="upper left", ncol=2, columnspacing=1.0, handlelength=1.1)

    # ---- (b) ratio to the best qsim at the same width ---------------------------
    def qbest(p, fam):
        return min(t[p + ("qsim", fam, 2)], t[p + ("qsim", fam, 4)])
    rmax = 0
    for i, (key, name, col, fam) in enumerate(CONFIGS):
        xs = [j + (i - (nc - 1) / 2) * w for j in range(len(points))]
        ys = [t[p + key] / qbest(p, fam) for p in points]
        rmax = max(rmax, max(ys))
        axR.bar(xs, ys, width=w - gap, color=col, linewidth=0)
        for x, y in zip(xs, ys):
            axR.text(x, y + 0.03, f"{y:.2f}", ha="center", va="bottom", fontsize=6.4, color=INK, rotation=90)
    axR.axhline(1.0, color=INK2, linewidth=0.9)
    axR.set_xticks(range(len(points))); axR.set_xticklabels(labels)
    axR.set_ylabel("wall time / best qsim at the same ISA width (x)")
    axR.set_ylim(0, rmax * 1.3)
    axR.set_title("(b) Relative to the best qsim cap at the same ISA width", loc="left")
    axR.set_xlim(-0.55, len(points) - 0.45)

    fig.suptitle("bluesv vs qsim 0.17 at equal ISA width, Xeon 8573C (10 cores): random U3 + brickwork-CZ circuit",
                 fontsize=11, x=0.02, ha="left")
    fig.subplots_adjust(left=0.06, right=0.99, top=0.85, bottom=0.11)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fig.savefig(OUT, dpi=150)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
