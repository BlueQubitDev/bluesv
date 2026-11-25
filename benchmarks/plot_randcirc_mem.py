"""Plot benchmarks/data/randcirc_mem.json as PNGs.

Companion to summarize_randcirc_mem.py: same JSON in, figures out instead of
markdown. Four figures:

  mem_peak.png     peak device memory vs n, against the 2**n * amp_bytes floors
  mem_ratio.png    peak / floor vs n — the single-vs-double-buffer verdict
  time.png         wall clock vs n, one panel per depth
  speedup.png      qsim time / bluesv time vs n, one line per depth

Usage:
    python benchmarks/plot_randcirc_mem.py benchmarks/data/randcirc_mem.json \
        [--out-dir benchmarks/data/plots]

PNGs land in benchmarks/data/ (gitignored) — plots regenerate, only this
script is committed.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullFormatter

GIB = float(1 << 30)
MIB = float(1 << 20)

# Series identity is fixed: (backend, dtype) -> (label, categorical slot).
# Slots 1-3 of the reference palette, validated all-pairs for light mode
# (worst CVD deltaE 9.2, normal-vision 24.0). Filters must not repaint these.
SERIES = [
    (("bluesv", "complex64"), "bluesv c64", "#2a78d6"),
    (("bluesv", "complex128"), "bluesv c128", "#eb6834"),
    (("qsim-cusv", "complex64"), "qsim-cusv c64", "#1baf7a"),
]

# Ordinal blue ramp (steps 250/400/550/700) for depth, which is ordered.
DEPTH_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
BASELINE = "#c3c2b7"


def style_axes(ax):
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(BASELINE)
    ax.tick_params(colors=MUTED, labelcolor=MUTED, labelsize=9)
    ax.yaxis.grid(True, color=GRID, linewidth=0.7)
    ax.set_axisbelow(True)


def plot_line(ax, xs, ys, color, label):
    ax.plot(
        xs, ys, color=color, linewidth=1.8, marker="o", markersize=6.5,
        markeredgecolor=SURFACE, markeredgewidth=1.2, label=label,
        clip_on=False, zorder=3,
    )


def end_label(ax, x, y, text, dy_frac=0.0):
    """Direct label just past the last point; dy_frac nudges collisions apart
    (fraction of the axis height, applied in the axis' own scale space)."""
    lo, hi = ax.get_ylim()
    if ax.get_yscale() == "log":
        y = y * (hi / lo) ** dy_frac
    else:
        y = y + (hi - lo) * dy_frac
    ax.annotate(
        text, (x, y), xytext=(8, 0), textcoords="offset points",
        va="center", ha="left", fontsize=9, color=INK2,
        annotation_clip=False,
    )


def gib_fmt(bytes_):
    if bytes_ >= GIB:
        v = bytes_ / GIB
        return f"{v:g} GiB"
    return f"{bytes_ / MIB:g} MiB"


def titles(ax_or_fig, title, subtitle, x=0.0):
    if isinstance(ax_or_fig, plt.Figure):
        ax_or_fig.suptitle(title, x=x, y=0.995, ha="left", fontsize=13,
                           color=INK, fontweight="bold")
        ax_or_fig.text(x, 0.945, subtitle, ha="left", fontsize=10, color=INK2)
    else:
        ax_or_fig.set_title(f"{title}\n", loc="left", fontsize=13, color=INK,
                            fontweight="bold")
        ax_or_fig.text(0.0, 1.03, subtitle, transform=ax_or_fig.transAxes,
                       fontsize=10, color=INK2)


def legend(ax, **kw):
    leg = ax.legend(frameon=False, fontsize=9, labelcolor=INK2, **kw)
    return leg


def fit_slope(points):
    """Least-squares peak = a * theory + c over n >= 22; (a, c) or None."""
    pts = [(t, p) for n, t, p in points if n >= 22]
    if len(pts) < 2:
        return None
    xs, ys = zip(*pts)
    mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
    sxx = sum((x - mx) ** 2 for x in xs)
    sxy = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    a = sxy / sxx
    return a, my - a * mx


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("json", help="randcirc_mem.json from the sweep")
    ap.add_argument("--out-dir", default="benchmarks/data/plots")
    ap.add_argument("--prefix", default="",
                    help="prepended to every PNG filename, e.g. gpumode_2_")
    args = ap.parse_args()

    with open(args.json) as f:
        data = json.load(f)
    ok = [r for r in data["results"] if r["status"] == "ok"]
    ns = sorted({r["nqubits"] for r in ok})
    depths = sorted({r["depth"] for r in ok})

    # mem[(backend, dtype)] = [(n, theory, peak)] with peak baseline-corrected
    # (idle CUDA context subtracted, same as the summarizer); memory is
    # depth-independent (spread ~0), so take the median peak over depths.
    by_key = defaultdict(list)
    for r in ok:
        by_key[(r["backend"], r["dtype"], r["nqubits"])].append(r)
    mem = defaultdict(list)
    best = {}  # (backend, dtype, n, depth) -> best_s
    for (b, d, n), rows in sorted(by_key.items()):
        # peak_alloc_bytes is already baseline-corrected by the sweep, and in
        # the multi-GPU sweep it is the sum over devices (the raw peak/baseline
        # fields are per-device lists there).
        peaks = sorted(r["peak_alloc_bytes"] for r in rows)
        mem[(b, d)].append((n, rows[0]["theoretical_bytes"],
                            peaks[len(peaks) // 2]))
        for r in rows:
            best[(b, d, n, r["depth"])] = r["best_s"]

    os.makedirs(args.out_dir, exist_ok=True)
    saved = []

    def save(fig, name):
        path = os.path.join(args.out_dir, args.prefix + name)
        fig.savefig(path, dpi=160, facecolor=SURFACE, bbox_inches="tight")
        plt.close(fig)
        saved.append(path)

    # ---- 1. peak memory vs n, with the amp_bytes floors -------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    ax.set_yscale("log", base=2)
    for amp_bytes in (8, 16):
        floor = [2**n * amp_bytes for n in ns]
        ax.plot(ns, floor, color=BASELINE, linewidth=1.0, linestyle=(0, (4, 3)),
                zorder=2)
    ymin = min(p for pts in mem.values() for _, _, p in pts)
    ymax = max(p for pts in mem.values() for _, _, p in pts)
    ax.set_ylim(ymin / 2, ymax * 2)
    nudge = {"bluesv c64": 0.045, "qsim-cusv c64": -0.045, "bluesv c128": 0.03}
    for key, label, color in SERIES:
        pts = mem[key]
        if not pts:            # e.g. c128 absent from a c64-only sweep
            continue
        plot_line(ax, [n for n, _, _ in pts], [p for _, _, p in pts],
                  color, label)
        end_label(ax, pts[-1][0], pts[-1][2], label, nudge.get(label, 0.0))
    ticks = [2**e * MIB for e in range(
        int(math.log2(ymin / MIB)) - 1, int(math.log2(ymax / MIB)) + 2, 2)]
    ax.yaxis.set_major_locator(FixedLocator(ticks))
    ax.yaxis.set_minor_formatter(NullFormatter())
    ax.set_yticklabels([gib_fmt(t) for t in ticks])
    ax.set_xticks(ns)
    ax.set_xlabel("qubits", fontsize=10, color=INK2)
    ax.set_ylabel("peak device memory", fontsize=10, color=INK2)
    titles(ax, "Peak GPU memory vs the single-state-vector floor",
           "cudaMemGetInfo delta minus idle context, median over depths "
           f"{depths} — dashed: 2ⁿ × amp_bytes floors")
    legend(ax, loc="upper left")
    save(fig, "mem_peak.png")

    # ---- 2. peak / floor ratio — the verdict ------------------------------
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    ax.set_yscale("log")
    ratios = [(key, [(n, p / t) for n, t, p in mem[key]])
              for key, _, _ in SERIES if mem[key]]
    rmax = max(r for _, pts in ratios for _, r in pts)
    ax.set_ylim(0.8, rmax * 2)
    for y, name in ((1.0, "single state vector (a=1)"),
                    (2.0, "double-buffered (a=2)")):
        ax.axhline(y, color=BASELINE, linewidth=1.0, linestyle=(0, (4, 3)),
                   zorder=2)
        ax.annotate(name, (ns[0], y), xytext=(0, 4), textcoords="offset points",
                    fontsize=8, color=MUTED)
    fits = []
    for key, label, color in SERIES:
        pts = mem[key]
        if not pts:
            continue
        plot_line(ax, [n for n, _, _ in pts], [p / t for n, t, p in pts],
                  color, label)
        f = fit_slope(pts)
        if f:
            fits.append(f"{label}: a={f[0]:.3f}, c={gib_fmt(f[1])}")
    ax.set_xticks(ns)
    ax.set_xlabel("qubits", fontsize=10, color=INK2)
    ax.set_ylabel("peak / floor", fontsize=10, color=INK2)
    titles(ax, "Peak memory as a multiple of one state vector",
           "flat library constant dominates at small n; a is the asymptote")
    ax.text(0.30, 0.96, "fit peak = a·2ⁿ·amp_bytes + c, n ≥ 22\n"
            + "\n".join(fits), transform=ax.transAxes, fontsize=9,
            color=INK2, va="top")
    legend(ax, loc="upper right")
    save(fig, "mem_ratio.png")

    # ---- 3. wall clock, one panel per depth -------------------------------
    fig, axes = plt.subplots(2, 2, figsize=(9.6, 6.4), sharex=True, sharey=True)
    fig.patch.set_facecolor(SURFACE)
    for ax, depth in zip(axes.flat, depths):
        style_axes(ax)
        ax.set_yscale("log")
        for key, label, color in SERIES:
            xs = [n for n in ns if (*key, n, depth) in best]
            plot_line(ax, xs, [best[(*key, n, depth)] for n in xs],
                      color, label)
        ax.set_title(f"depth {depth}", loc="left", fontsize=10, color=INK2)
        ax.set_xticks(ns)
    for ax in axes[-1]:
        ax.set_xlabel("qubits", fontsize=10, color=INK2)
    for ax in axes[:, 0]:
        ax.set_ylabel("best wall clock (s)", fontsize=10, color=INK2)
    titles(fig, "Wall clock (secondary metric)",
           f"best of {data['config']['repeats']} runs, log scale, "
           "shared axes across panels", x=0.07)
    legend(axes[0, 0], loc="upper left")
    fig.subplots_adjust(top=0.88, hspace=0.3)
    save(fig, "time.png")

    # ---- 4. bluesv c64 speedup over qsim, one line per depth --------------
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    fig.patch.set_facecolor(SURFACE)
    style_axes(ax)
    for depth, color in zip(depths, DEPTH_RAMP):
        xs = [n for n in ns
              if ("bluesv", "complex64", n, depth) in best
              and ("qsim-cusv", "complex64", n, depth) in best]
        ys = [best[("qsim-cusv", "complex64", n, depth)]
              / best[("bluesv", "complex64", n, depth)] for n in xs]
        plot_line(ax, xs, ys, color, f"depth {depth}")
        end_label(ax, xs[-1], ys[-1], f"d={depth}")
    ax.axhline(1.0, color=BASELINE, linewidth=1.0, linestyle=(0, (4, 3)),
               zorder=2)
    ax.annotate("parity", (ns[0], 1.0), xytext=(0, 4),
                textcoords="offset points", fontsize=8, color=MUTED)
    ax.set_ylim(bottom=0)
    ax.set_xticks(ns)
    ax.set_xlabel("qubits", fontsize=10, color=INK2)
    ax.set_ylabel("qsim time / bluesv time", fontsize=10, color=INK2)
    titles(ax, "bluesv c64 speedup over qsim-cusv c64",
           "above the line bluesv is faster; depth in one ordered blue ramp")
    legend(ax, loc="upper right")
    save(fig, "speedup.png")

    for p in saved:
        print(p)


if __name__ == "__main__":
    main()
