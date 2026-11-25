#!/usr/bin/env python3
"""Plots for docs/RESULTS_randcirc_mem_native_cpu.md, generated from the JSON data.

Reads the native C++ engine sweep (``randcirc_mem_cpu_native.json`` n=20..28
and ``randcirc_mem_cpu_native_n30.json`` n=30) and the previous edition's
Numba run ``20260901-223140-4d52da`` (``randcirc_mem_cpu_v2.json``, "run 2"
in docs/RESULTS_randcirc_mem_cpu.md) and writes two PNGs to ``benchmarks/plots/``:

* ``randcirc_cpu_native_walltime.png`` -- ``best_s`` vs n (log y) for qsim-cpu,
  native bluesv-cpu and Numba bluesv-cpu at depth 10 and 30, plus a lower
  panel of the native/qsim and native/Numba time ratios computed here from
  ``best_s`` for matching (n, depth).
* ``randcirc_cpu_native_memory.png`` -- memory ``ratio`` =
  (peak RSS - baseline) / (2^n * 8 B) at depth 10 (the depth the results
  table quotes), drawn as ``ratio - 1`` on a log axis so the n >= 24 values
  stay readable; the tick labels read as the ratio itself.

Every number on the figures comes from the JSON records; nothing is typed in.
``best_s`` is ``min(times_s)`` and ``ratio`` is
``(peak_rss_bytes - baseline_rss_bytes) / theoretical_bytes`` exactly as
``benchmarks/randcirc_mem_cpu.py`` stores them.

Usage: ``python benchmarks/plot_randcirc_mem_cpu_native.py``
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "data")
OUT = os.path.join(HERE, "plots")

NATIVE_FILES = ["randcirc_mem_cpu_native.json", "randcirc_mem_cpu_native_n30.json"]
NUMBA_FILE = "randcirc_mem_cpu_v2.json"  # run 20260901-223140-4d52da
NUMBA_NQUBITS = [22, 26, 28, 30]  # the sizes the results table quotes
MEMORY_DEPTH = 10  # the depth whose ratios the "Peak memory" table shows

MACHINE = "Xeon 8370C 20 CPUs, complex64, fusion cap 4"

# Categorical hues (validated, fixed order): 1 blue, 2 orange, 3 aqua.
COLOR = {"qsim-cpu": "#2a78d6", "native": "#eb6834", "numba": "#1baf7a"}
LABEL = {"qsim-cpu": "qsim-cpu", "native": "bluesv-cpu native (C++ AVX-512)",
         "numba": "bluesv-cpu Numba (prev. edition)"}
MARKER = {10: "o", 30: "s"}
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def load_points(fname):
    with open(os.path.join(DATA, fname)) as fh:
        d = json.load(fh)
    return [r for r in d["results"] if r["status"] == "ok"]


def index(points):
    """{(backend, depth, n): record}"""
    return {(r["backend"], r["depth"], r["nqubits"]): r for r in points}


def series(idx, backend, depth, ns, key):
    xs, ys = [], []
    for n in ns:
        r = idx.get((backend, depth, n))
        if r is not None:
            xs.append(n)
            ys.append(r[key])
    return xs, ys


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def main():
    os.makedirs(OUT, exist_ok=True)

    native = index(sum((load_points(f) for f in NATIVE_FILES), []))
    numba_all = index(load_points(NUMBA_FILE))
    numba = {k: v for k, v in numba_all.items()
             if k[0] == "bluesv-cpu" and k[2] in NUMBA_NQUBITS}

    ns = sorted({k[2] for k in native})
    depths = sorted({k[1] for k in native})
    numba_ns = sorted({k[2] for k in numba})

    # ---- print the numbers the figures encode ------------------------------
    print(f"# native sweep: n={ns}, depths={depths}")
    print(f"# Numba run ({NUMBA_FILE}): n={numba_ns}")
    print("\n# best_s [s] and time ratios (computed from best_s)")
    hdr = ("n", "d", "qsim", "native", "numba", "native/qsim", "native/numba")
    print("{:>3} {:>3} {:>9} {:>9} {:>9} {:>12} {:>13}".format(*hdr))
    for n in ns:
        for d in depths:
            q = native[("qsim-cpu", d, n)]["best_s"]
            b = native[("bluesv-cpu", d, n)]["best_s"]
            nb = numba.get(("bluesv-cpu", d, n), {}).get("best_s")
            print("{:>3} {:>3} {:>9.4f} {:>9.4f} {:>9} {:>12.3f} {:>13}".format(
                n, d, q, b, f"{nb:.4f}" if nb else "-", b / q,
                f"{b / nb:.3f}" if nb else "-"))

    print(f"\n# memory ratio (peak RSS - baseline) / (2^n * 8 B), depth {MEMORY_DEPTH}")
    print("{:>3} {:>10} {:>12} {:>12}".format("n", "theory GiB", "bluesv-cpu", "qsim-cpu"))
    for n in ns:
        b = native[("bluesv-cpu", MEMORY_DEPTH, n)]
        q = native[("qsim-cpu", MEMORY_DEPTH, n)]
        print("{:>3} {:>10.3f} {:>12.5f} {:>12.5f}".format(
            n, b["theoretical_bytes"] / 2**30, b["ratio"], q["ratio"]))

    # ---- figure 1: wall clock + ratios ---------------------------------------
    fig, (ax, axr) = plt.subplots(
        2, 1, figsize=(8.5, 8.2), sharex=True,
        gridspec_kw=dict(height_ratios=[3, 1.6], hspace=0.08))
    fig.patch.set_facecolor("#fcfcfb")
    for a in (ax, axr):
        a.set_facecolor("#fcfcfb")
        style_axes(a)

    for d in depths:
        xs, ys = series(native, "qsim-cpu", d, ns, "best_s")
        ax.plot(xs, ys, color=COLOR["qsim-cpu"], marker=MARKER[d], ms=7,
                lw=2, mec="#fcfcfb", mew=1.2)
        xs, ys = series(native, "bluesv-cpu", d, ns, "best_s")
        ax.plot(xs, ys, color=COLOR["native"], marker=MARKER[d], ms=7,
                lw=2, mec="#fcfcfb", mew=1.2)
        xs, ys = series(numba, "bluesv-cpu", d, numba_ns, "best_s")
        ax.plot(xs, ys, color=COLOR["numba"], marker=MARKER[d], ms=7,
                lw=1.6, ls="--", alpha=0.75, mec="#fcfcfb", mew=1.2)

    ax.set_yscale("log")
    ax.set_ylabel("best of repeats, simulation only  [s]", color=INK)
    ax.set_title(f"Random U3 + brickwork CZ, wall clock\n{MACHINE}",
                 color=INK, fontsize=11, loc="left")

    handles = [
        Line2D([], [], color=COLOR["qsim-cpu"], lw=2, label=LABEL["qsim-cpu"]),
        Line2D([], [], color=COLOR["native"], lw=2, label=LABEL["native"]),
        Line2D([], [], color=COLOR["numba"], lw=1.6, ls="--", alpha=0.75,
               label=LABEL["numba"]),
        Line2D([], [], color=INK2, marker=MARKER[10], ls="none", ms=7,
               label="depth 10"),
        Line2D([], [], color=INK2, marker=MARKER[30], ls="none", ms=7,
               label="depth 30"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9,
              labelcolor=INK)

    # lower panel: time ratios, computed from best_s
    for d in depths:
        rq_x, rq_y, rn_x, rn_y = [], [], [], []
        for n in ns:
            b = native[("bluesv-cpu", d, n)]["best_s"]
            rq_x.append(n)
            rq_y.append(b / native[("qsim-cpu", d, n)]["best_s"])
            nb = numba.get(("bluesv-cpu", d, n))
            if nb is not None:
                rn_x.append(n)
                rn_y.append(b / nb["best_s"])
        axr.plot(rq_x, rq_y, color=COLOR["qsim-cpu"], marker=MARKER[d], ms=7,
                 lw=2, mec="#fcfcfb", mew=1.2)
        axr.plot(rn_x, rn_y, color=COLOR["numba"], marker=MARKER[d], ms=7,
                 lw=1.6, ls="--", alpha=0.75, mec="#fcfcfb", mew=1.2)
    axr.axhline(1.0, color=INK2, lw=1, ls=":")
    axr.set_ylim(0, 1.4)  # headroom above the 1.0 line for the legend
    axr.set_ylabel("native time / other", color=INK)
    axr.set_xlabel("qubits n  (state vector = 2^n complex64)", color=INK)
    axr.set_xticks(ns)
    axr.legend(handles=[
        Line2D([], [], color=COLOR["qsim-cpu"], lw=2, label="native / qsim-cpu"),
        Line2D([], [], color=COLOR["numba"], lw=1.6, ls="--", alpha=0.75,
               label="native / Numba"),
    ], loc="upper right", frameon=False, fontsize=9, labelcolor=INK, ncol=2)

    out1 = os.path.join(OUT, "randcirc_cpu_native_walltime.png")
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: memory ratio ----------------------------------------------
    fig, ax = plt.subplots(figsize=(8.5, 5.2))
    fig.patch.set_facecolor("#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    style_axes(ax)

    for backend, ckey in (("bluesv-cpu", "native"), ("qsim-cpu", "qsim-cpu")):
        xs, ys = series(native, backend, MEMORY_DEPTH, ns, "ratio")
        excess = [y - 1.0 for y in ys]
        ax.plot(xs, excess, color=COLOR[ckey], marker="o", ms=7, lw=2,
                mec="#fcfcfb", mew=1.2,
                label=LABEL[ckey] if ckey == "native" else "qsim-cpu")
        for x, y in zip(xs, ys):
            ax.annotate(f"{y:.4f}" if y < 1.01 else f"{y:.3f}", (x, y - 1.0),
                        textcoords="offset points",
                        xytext=(8, -3 if backend == "qsim-cpu" else 5),
                        fontsize=8, color=INK2)

    ax.set_yscale("log")
    # The axis is ratio - 1 on a log scale; label the ticks with the ratio so
    # the reader sees "1.001" rather than "1e-3". ratio = 1.0 is the floor.
    ticks = [1.0, 0.1, 0.01, 0.001, 1e-4]
    ax.set_yticks(ticks)
    ax.set_yticklabels([f"{1 + t:g}" for t in ticks])
    ax.set_ylim(1e-4, 2.0)
    ax.axhline(1.0, color=INK2, lw=1, ls=":")
    ax.text(ns[0], 1.0, "ratio 2 = two state vectors", va="bottom", ha="left",
            fontsize=8, color=INK2)
    ax.set_xticks(ns)
    ax.set_xlabel("qubits n  (one state vector = 2^n x 8 B)", color=INK)
    ax.set_ylabel("peak alloc / one state vector\n"
                  "(ratio, log scale of the excess above 1.0)", color=INK)
    ax.set_title(f"Peak host memory, depth {MEMORY_DEPTH}: "
                 "(peak RSS - baseline) / (2^n x 8 B)\n"
                 f"{MACHINE}", color=INK, fontsize=11, loc="left")
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK)

    out2 = os.path.join(OUT, "randcirc_cpu_native_memory.png")
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nwrote {out1}\nwrote {out2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
