"""M6d figure: wall clock vs n for bluesv on 4 GPUs against the same-box
2-GPU references (bluesv, qsim-cusv on the NVLink pair) and the single-GPU
sweep, one panel per depth.

    python benchmarks/plot_randcirc_mem_4gpu.py \
        [--four benchmarks/data/randcirc_mem_4gpu_20260917.json] \
        [--two benchmarks/data/randcirc_mem_2gpu_samebox_20260917.json] \
        [--one benchmarks/data/randcirc_mem.json] \
        [--out benchmarks/plots/randcirc_mem_4gpu_20260917.png]

Own script rather than a mode of plot_randcirc_mem.py: that one keys series
on (backend, dtype) inside a single JSON, whereas here the series are
(backend, ngpus) drawn from three JSONs, two of which predate the ``ngpus``
field (the 2-GPU file is ngpus=2 by construction, the single-GPU file is
ngpus=1).  Only complex64 and ``status == "ok"`` points are drawn; a point
that failed or timed out is simply absent from its line.

Encoding: hue is the backend (bluesv blue, qsim aqua -- the same slots as
plot_randcirc_mem.py), the device count is line style + marker (4 GPUs
solid/filled, 2 GPUs dashed/open, 1 GPU dotted/small), so the two dimensions
of identity never share a channel and the legend reads as a 2x3 grid.
"""

import argparse
import json
import math
import os
from collections import defaultdict

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter

# categorical slots 1 and 3 of the reference palette (adjacent-pair CVD
# deltaE 9.2, normal-vision 24.0 in light mode), same as plot_randcirc_mem.py
HUE = {"bluesv": "#2a78d6", "qsim-cusv": "#1baf7a"}
LABEL = {"bluesv": "bluesv", "qsim-cusv": "qsim-cusv"}
# device count -> (linestyle, marker, marker fill, marker size)
STYLE = {4: ("-", "o", True, 6.5), 2: ("--", "s", False, 6), 1: (":", "^", False, 5.5)}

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
    ax.yaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def load(path, ngpus_default, min_n=0):
    """{(backend, ngpus, depth): {n: best_s}} for the ok complex64 points."""
    out = defaultdict(dict)
    if path is None or not os.path.exists(path):
        return out
    with open(path) as fh:
        data = json.load(fh)
    for r in data.get("results", []):
        if r.get("status") != "ok" or r.get("dtype") != "complex64":
            continue
        g = r.get("ngpus") or ngpus_default
        if r["nqubits"] < min_n:
            continue
        out[(r["backend"], g, r["depth"])][r["nqubits"]] = r["best_s"]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--four",
                    default="benchmarks/data/randcirc_mem_4gpu_20260917.json")
    ap.add_argument("--two",
                    default="benchmarks/data/randcirc_mem_2gpu_samebox_20260917.json")
    ap.add_argument("--one", default="benchmarks/data/randcirc_mem.json",
                    help="single-GPU sweep (records carry no ngpus field)")
    ap.add_argument("--min-n", type=int, default=26,
                    help="drop points below this n (the single-GPU sweep "
                         "starts at 10; the 4-GPU one at 26)")
    ap.add_argument("--out",
                    default="benchmarks/plots/randcirc_mem_4gpu_20260917.png")
    args = ap.parse_args()

    series = {}
    series.update(load(args.four, 4, args.min_n))
    series.update(load(args.two, 2, args.min_n))
    series.update(load(args.one, 1, args.min_n))
    if not series:
        raise SystemExit("no ok complex64 points in any input")

    depths = sorted({d for (_, _, d) in series})
    ns = sorted({n for pts in series.values() for n in pts})
    ncol = 2
    nrow = math.ceil(len(depths) / ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(10.5, 3.9 * nrow),
                             sharex=True, sharey=True, squeeze=False)
    fig.patch.set_facecolor(SURFACE)

    order = [("bluesv", 4), ("bluesv", 2), ("bluesv", 1),
             ("qsim-cusv", 2), ("qsim-cusv", 1)]
    present = [k for k in order if any((k[0], k[1], d) in series for d in depths)]

    for ax, depth in zip(axes.flat, depths):
        style_axes(ax)
        for backend, g in present:
            pts = series.get((backend, g, depth))
            if not pts:
                continue
            xs = sorted(pts)
            ys = [pts[n] for n in xs]
            ls, mk, filled, ms = STYLE[g]
            ax.plot(xs, ys, ls, color=HUE[backend], linewidth=2, marker=mk,
                    markersize=ms,
                    markerfacecolor=HUE[backend] if filled else SURFACE,
                    markeredgecolor=HUE[backend], markeredgewidth=1.6,
                    zorder=3 if g == 4 else 2)
            # direct label at the right end of the headline series only:
            # qsim-2 at n=34 sits on top of bluesv-4 at n=35 in the d=10
            # panel, so the legend carries the other four
            if (backend, g) == ("bluesv", 4):
                ax.annotate(f"{LABEL[backend]}, {g} GPU{'s' if g > 1 else ''}",
                            (xs[-1], ys[-1]), xytext=(6, 0),
                            textcoords="offset points", fontsize=8.5,
                            color=INK2, va="center")
        ax.set_yscale("log")
        ax.set_title(f"depth {depth}", fontsize=10.5, color=INK, loc="left")
        ax.xaxis.set_major_locator(FixedLocator(ns))
        ax.yaxis.set_minor_formatter(NullFormatter())
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    for ax in axes.flat[len(depths):]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("qubits n", fontsize=9.5, color=INK2)
    for row in axes:
        row[0].set_ylabel("best of repeats, s (log)", fontsize=9.5, color=INK2)
    axes[0][0].set_xlim(min(ns) - 0.6, max(ns) + 2.2)

    handles = []
    for backend, g in present:
        ls, mk, filled, ms = STYLE[g]
        handles.append(Line2D(
            [], [], color=HUE[backend], linestyle=ls, linewidth=2, marker=mk,
            markersize=ms, markerfacecolor=HUE[backend] if filled else SURFACE,
            markeredgecolor=HUE[backend], markeredgewidth=1.6,
            label=f"{LABEL[backend]}, {g} GPU{'s' if g > 1 else ''}"))
    fig.legend(handles=handles, loc="upper center", ncol=len(handles),
               frameon=False, fontsize=9, labelcolor=INK2,
               bbox_to_anchor=(0.5, 0.935))
    fig.suptitle("Random U3 + brickwork-CZ circuits, complex64: wall clock "
                 "per apply\nbluesv on 4 A100-80GB (two NVLink pairs joined "
                 "over PCIe) vs the same box's NVLink pair and one GPU",
                 fontsize=11, color=INK, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.91))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"wrote {args.out}: depths {depths}, series "
          f"{[f'{b}-{g}' for b, g in present]}")


if __name__ == "__main__":
    main()
