#!/usr/bin/env python3
"""Plots for docs/RESULTS_randcirc_cpu_threads_avx2.md, generated from the JSON data.

Reads the AVX2 thread sweep ``randcirc_cpu_threads_avx2.json`` (bluesv-cpu and
qsim-cpu both on their AVX2 kernels, n in {24, 26, 28}, depth 10, threads in
{1, 2, 4, 8, 10, 16, 20}) and, when present, ``randcirc_cpu_threads_avx2_n28d30.json``
(the same sweep at n=28 depth 30) and the previous edition's AVX-512 run
``randcirc_mem_cpu_native.json`` (20 threads), and writes two PNGs to
``benchmarks/plots/``:

* ``randcirc_cpu_threads_avx2_walltime.png`` -- ``best_s`` vs threads, log-log,
  one line per (backend, n): bluesv solid, qsim dashed, one colour per n.
* ``randcirc_cpu_threads_avx2_ratio.png`` -- two panels. Left: the bluesv/qsim
  time ratio vs threads per n (the n28d30 points with their own marker, the
  AVX-512 20-thread ratios as hollow markers). Right: parallel speedup
  ``best_s(1) / best_s(T)`` vs T per backend and n, the ideal line, and a
  vertical mark at the physical core count.

Every number on the figures comes from the JSON records; nothing is typed in.
``best_s`` is ``min(times_s)`` exactly as ``benchmarks/randcirc_mem_cpu.py``
stores it. The physical core count is ``machine.physical_cores`` when the
sweep recorded it and otherwise ``machine.cpu_count // 2`` (the box is SMT2).

Usage: ``python benchmarks/plot_randcirc_cpu_threads_avx2.py [--data-dir D] [--out-dir O]``
"""
from __future__ import annotations

import argparse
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

SWEEP_FILE = "randcirc_cpu_threads_avx2.json"
N28D30_FILE = "randcirc_cpu_threads_avx2_n28d30.json"  # optional
AVX512_FILE = "randcirc_mem_cpu_native.json"  # optional, previous edition
SWEEP_DEPTH = 10
SMT = 2  # threads per physical core on the Xeon 8370C VM

# Categorical hues (validated, fixed order): 1 blue, 2 orange, 3 aqua; one per n.
COLORS = ["#2a78d6", "#eb6834", "#1baf7a"]
STYLE = {"bluesv-cpu": dict(ls="-", marker="o"), "qsim-cpu": dict(ls="--", marker="s")}
BG = "#fcfcfb"
INK = "#0b0b0b"
INK2 = "#52514e"
GRID = "#e4e3df"


def load(fname, data_dir):
    path = os.path.join(data_dir, fname)
    if not os.path.isfile(path):
        return None
    with open(path) as fh:
        return json.load(fh)


def ok_records(doc):
    return [r for r in doc["results"] if r.get("status") == "ok"]


def index(records):
    """{(backend, n, depth, threads): record}"""
    return {(r["backend"], r["nqubits"], r["depth"], r["threads"]): r for r in records}


def style_axes(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelcolor=INK)
    ax.grid(True, axis="both", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def thread_axis(ax, threads):
    ax.set_xscale("log", base=2)
    ax.set_xticks(threads)
    ax.set_xticklabels([str(t) for t in threads])
    ax.minorticks_off()
    ax.set_xlabel("threads", color=INK)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--data-dir", default=DATA)
    ap.add_argument("--out-dir", default=OUT)
    args = ap.parse_args(argv)
    os.makedirs(args.out_dir, exist_ok=True)

    doc = load(SWEEP_FILE, args.data_dir)
    if doc is None:
        print(f"missing {os.path.join(args.data_dir, SWEEP_FILE)}", file=sys.stderr)
        return 1
    sweep = index(r for r in ok_records(doc) if r["depth"] == SWEEP_DEPTH)
    if not sweep:
        print("no ok records at depth", SWEEP_DEPTH, file=sys.stderr)
        return 1

    ns = sorted({k[1] for k in sweep})
    threads = sorted({k[3] for k in sweep})
    backends = [b for b in STYLE if any(k[0] == b for k in sweep)]
    isas = sorted({r.get("isa", "?") for r in sweep.values()})
    isa = "/".join(isas).upper()
    machine = doc.get("machine", {})
    cpu_count = machine.get("cpu_count")
    phys = machine.get("physical_cores") or (cpu_count // SMT if cpu_count else None)
    color = {n: COLORS[i] for i, n in enumerate(ns)}
    title_machine = (f"Xeon 8370C, {cpu_count} CPUs, both engines on {isa} kernels, "
                     f"depth {SWEEP_DEPTH}, complex64, fusion cap 4")

    d30 = {}
    doc30 = load(N28D30_FILE, args.data_dir)
    if doc30 is not None:
        d30 = index(ok_records(doc30))
    avx512 = {}
    doc512 = load(AVX512_FILE, args.data_dir)
    if doc512 is not None:
        for r in ok_records(doc512):
            if r["depth"] == SWEEP_DEPTH and r["nqubits"] in ns:
                avx512[(r["backend"], r["nqubits"])] = r

    def best(idx, backend, n, depth, t):
        r = idx.get((backend, n, depth, t))
        return None if r is None else r["best_s"]

    # ---- print the numbers the figures encode ------------------------------
    print(f"# sweep: n={ns} threads={threads} backends={backends} isa={isas} "
          f"cpu_count={cpu_count} physical_cores={phys}")
    print("\n# best_s [s], bluesv/qsim ratio and speedup vs 1 thread, depth", SWEEP_DEPTH)
    print("{:>3} {:>3} {:>9} {:>9} {:>7} {:>8} {:>8}".format(
        "n", "T", "bluesv", "qsim", "ratio", "sp_blue", "sp_qsim"))
    for n in ns:
        for t in threads:
            b = best(sweep, "bluesv-cpu", n, SWEEP_DEPTH, t)
            q = best(sweep, "qsim-cpu", n, SWEEP_DEPTH, t)
            b1 = best(sweep, "bluesv-cpu", n, SWEEP_DEPTH, threads[0])
            q1 = best(sweep, "qsim-cpu", n, SWEEP_DEPTH, threads[0])
            f = lambda v: "-" if v is None else f"{v:.4f}"  # noqa: E731
            print("{:>3} {:>3} {:>9} {:>9} {:>7} {:>8} {:>8}".format(
                n, t, f(b), f(q),
                "-" if b is None or q is None else f"{b / q:.3f}",
                "-" if b is None or b1 is None else f"{b1 / b:.2f}",
                "-" if q is None or q1 is None else f"{q1 / q:.2f}"))
    if d30:
        print(f"\n# {N28D30_FILE}: bluesv/qsim ratio")
        for (bk, n, dep, t), r in sorted(d30.items()):
            if bk == "bluesv-cpu" and ("qsim-cpu", n, dep, t) in d30:
                q = d30[("qsim-cpu", n, dep, t)]["best_s"]
                print(f"  n={n} d={dep} T={t}: {r['best_s']:.4f} / {q:.4f} = {r['best_s'] / q:.3f}")
    if avx512:
        print(f"\n# {AVX512_FILE} (AVX-512, previous edition), depth {SWEEP_DEPTH}")
        for n in ns:
            b = avx512.get(("bluesv-cpu", n))
            q = avx512.get(("qsim-cpu", n))
            if b and q:
                print(f"  n={n} T={q.get('qsim_cpu_threads')}: {b['best_s']:.4f} / "
                      f"{q['best_s']:.4f} = {b['best_s'] / q['best_s']:.3f}")

    # ---- figure 1: wall clock vs threads, log-log ----------------------------
    fig, ax = plt.subplots(figsize=(8.5, 6.0))
    fig.patch.set_facecolor(BG)
    ax.set_facecolor(BG)
    style_axes(ax)
    for n in ns:
        for bk in backends:
            xs = [t for t in threads if (bk, n, SWEEP_DEPTH, t) in sweep]
            ys = [sweep[(bk, n, SWEEP_DEPTH, t)]["best_s"] for t in xs]
            ax.plot(xs, ys, color=color[n], lw=2, ms=7, mec=BG, mew=1.2, **STYLE[bk])
            if xs:
                ax.annotate(f"n={n} {bk.split('-')[0]}", (xs[-1], ys[-1]),
                            textcoords="offset points", xytext=(6, -3),
                            fontsize=8, color=INK2)
    ax.set_yscale("log")
    thread_axis(ax, threads)
    ax.set_ylabel("best of repeats, simulation only  [s]", color=INK)
    ax.set_title(f"Random U3 + brickwork CZ, wall clock vs threads\n{title_machine}",
                 color=INK, fontsize=11, loc="left")
    handles = [Line2D([], [], color=color[n], lw=2, label=f"n = {n}") for n in ns]
    handles += [Line2D([], [], color=INK2, lw=2, label=bk, **STYLE[bk]) for bk in backends]
    ax.legend(handles=handles, loc="lower left", frameon=False, fontsize=9,
              labelcolor=INK, ncol=2)
    out1 = os.path.join(args.out_dir, "randcirc_cpu_threads_avx2_walltime.png")
    fig.savefig(out1, dpi=150, bbox_inches="tight")
    plt.close(fig)

    # ---- figure 2: ratio panel + speedup panel --------------------------------
    fig, (axr, axs) = plt.subplots(1, 2, figsize=(12.5, 5.4))
    fig.patch.set_facecolor(BG)
    for a in (axr, axs):
        a.set_facecolor(BG)
        style_axes(a)

    # left: bluesv/qsim time ratio vs threads
    ratio_max = 0.0
    for n in ns:
        xs, ys = [], []
        for t in threads:
            b = best(sweep, "bluesv-cpu", n, SWEEP_DEPTH, t)
            q = best(sweep, "qsim-cpu", n, SWEEP_DEPTH, t)
            if b is not None and q is not None:
                xs.append(t)
                ys.append(b / q)
        axr.plot(xs, ys, color=color[n], lw=2, marker="o", ms=7, mec=BG, mew=1.2,
                 label=f"n = {n}, depth {SWEEP_DEPTH}")
        ratio_max = max([ratio_max] + ys)
    d30_keys = sorted({(n, dep) for (bk, n, dep, t) in d30})
    for n, dep in d30_keys:
        xs, ys = [], []
        for t in sorted({k[3] for k in d30 if k[1] == n and k[2] == dep}):
            b = best(d30, "bluesv-cpu", n, dep, t)
            q = best(d30, "qsim-cpu", n, dep, t)
            if b is not None and q is not None:
                xs.append(t)
                ys.append(b / q)
        axr.plot(xs, ys, color=color.get(n, INK2), lw=1.4, ls=":", marker="^", ms=8,
                 mec=BG, mew=1.2, label=f"n = {n}, depth {dep}")
    for n in ns:
        b = avx512.get(("bluesv-cpu", n))
        q = avx512.get(("qsim-cpu", n))
        t = q.get("qsim_cpu_threads") if q else None
        if b and q and t:
            axr.plot([t], [b["best_s"] / q["best_s"]], ls="none", marker="D", ms=8,
                     mfc=BG, mec=color[n], mew=1.8,
                     label=f"n = {n}, AVX-512 (prev. edition)" if n == ns[0] else None)
    axr.axhline(1.0, color=INK2, lw=1, ls=":")
    thread_axis(axr, threads)
    axr.set_ylabel("bluesv-cpu time / qsim-cpu time", color=INK)
    axr.set_ylim(0, max(1.15, 1.2 * ratio_max))  # headroom above the 1.0 line
    axr.set_title("bluesv / qsim ratio vs threads\n(below 1 = bluesv faster)",
                  color=INK, fontsize=11, loc="left")
    handles, labels = axr.get_legend_handles_labels()
    if avx512:
        # one hollow-diamond entry stands for every n (colour follows n)
        labels = [lb.replace(f"n = {ns[0]}, AVX-512", "hollow: AVX-512") for lb in labels]
    axr.legend(handles, labels, loc="best", frameon=False, fontsize=8, labelcolor=INK)

    # right: parallel speedup best_s(1) / best_s(T)
    t0 = threads[0]
    for n in ns:
        for bk in backends:
            base = best(sweep, bk, n, SWEEP_DEPTH, t0)
            if base is None:
                continue
            xs = [t for t in threads if (bk, n, SWEEP_DEPTH, t) in sweep]
            ys = [base / sweep[(bk, n, SWEEP_DEPTH, t)]["best_s"] for t in xs]
            axs.plot(xs, ys, color=color[n], lw=2, ms=7, mec=BG, mew=1.2, **STYLE[bk])
    axs.plot([threads[0], threads[-1]], [threads[0] / t0, threads[-1] / t0],
             color=INK2, lw=1, ls=":", label="ideal")
    if phys:
        axs.axvline(phys, color=INK2, lw=1, ls="-.")
        axs.text(phys, axs.get_ylim()[1], f" {phys} physical cores", va="top", ha="left",
                 fontsize=8, color=INK2)
    thread_axis(axs, threads)
    axs.set_yscale("log", base=2)
    axs.set_yticks(threads)
    axs.set_yticklabels([str(t) for t in threads])
    axs.set_ylabel(f"speedup  best_s({t0}) / best_s(T)", color=INK)
    axs.set_title("Parallel speedup vs threads", color=INK, fontsize=11, loc="left")
    handles = [Line2D([], [], color=color[n], lw=2, label=f"n = {n}") for n in ns]
    handles += [Line2D([], [], color=INK2, lw=2, label=bk, **STYLE[bk]) for bk in backends]
    handles.append(Line2D([], [], color=INK2, lw=1, ls=":", label="ideal"))
    axs.legend(handles=handles, loc="upper left", frameon=False, fontsize=8,
               labelcolor=INK, ncol=2)

    fig.suptitle(title_machine, x=0.01, ha="left", color=INK2, fontsize=9)
    fig.tight_layout()
    out2 = os.path.join(args.out_dir, "randcirc_cpu_threads_avx2_ratio.png")
    fig.savefig(out2, dpi=150, bbox_inches="tight")
    plt.close(fig)

    print(f"\nwrote {out1}\nwrote {out2}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
