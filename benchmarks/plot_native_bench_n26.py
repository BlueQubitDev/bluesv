"""Bar chart of per-fused-record cost at n=26 complex64, 20 threads, from
measured JSON only (no hand-typed numbers).

Inputs:
  --bench  JSON written by `python src/bluesv/cpu/native/bench.py 26 20 --json PATH`
  --sweep  JSON written by benchmarks/randcirc_mem_cpu.py containing the
           n=26 d=10 bluesv-cpu (for the fused record count, `ncalls`) and
           qsim-cpu (for `best_s`) results; qsim per record = best_s / ncalls.

Run from the repo root:
  python benchmarks/plot_native_bench_n26.py
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ap = argparse.ArgumentParser()
ap.add_argument("--bench", default="benchmarks/data/native_bench_n26.json")
ap.add_argument("--sweep", default="benchmarks/data/randcirc_mem_cpu_native_n26d10_20260907.json")
ap.add_argument("--depth", type=int, default=10)
ap.add_argument("--block-bits", type=int, default=16, help="L2 block size used for the blocked rows")
ap.add_argument("--out", default="benchmarks/plots/native_bench_n26_per_record.png")
args = ap.parse_args()

bench = json.load(open(args.bench))
sweep = json.load(open(args.sweep))
n, threads = bench["n"], bench["threads"]
ms = {c["name"]: c["ms"] for c in bench["cases"]}


def sweep_row(backend):
    rows = [r for r in sweep["results"] if r["backend"] == backend
            and r["nqubits"] == n and r["depth"] == args.depth and r["status"] == "ok"]
    assert len(rows) == 1, (backend, rows)
    return rows[0]


nrec = sweep_row("bluesv-cpu")["ncalls"]          # fused records at this (n, depth)
qsim_best = sweep_row("qsim-cpu")["best_s"]
qsim_ms = 1e3 * qsim_best / nrec

floor = ms["threaded scale pass (DRAM floor)"]
bb = args.block_bits
rows = [  # (label, ms, group)
    ("in-place scale pass (DRAM floor)", floor, "floor"),
    ("native k=1, target 5, full pass", ms["k=1 target 5"], "native"),
    (f"native k=1, target {n - 1}, full pass", ms["k=1 target 25"], "native"),
    (f"native k=2, targets (5,{n - 1}), full pass", ms["k=2 targets (5,25)"], "native"),
    ("native k=4, all targets >= 3, full pass", ms["k=4 targets (3,9,15,25)"], "native"),
    (f"native k=4, targets (0,1,2,{n - 1}), full pass", ms["k=4 targets (0,1,2,25)"], "native"),
    (f"native k=2 inside an L2-blocked run (2^{bb} amps)", ms[f"k=2 apply_run block_bits={bb}"], "native"),
    (f"native k=4 inside an L2-blocked run (2^{bb} amps)", ms[f"k=4 apply_run block_bits={bb}"], "native"),
    (f"qsim-cpu, per fused record ({qsim_best:.3f} s / {nrec})", qsim_ms, "qsim"),
]

print(f"n={n} complex64 threads={threads}; fused records at d={args.depth}: {nrec}")
for label, v, _ in rows:
    print(f"{label:52s} {v:6.2f} ms")

# Colors: reference palette, light mode.  Native = series-1 blue, qsim =
# series-2 orange (engine identity), floor = neutral gray; text wears ink.
COL = {"native": "#2a78d6", "qsim": "#eb6834", "floor": "#9a9891"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"

fig, ax = plt.subplots(figsize=(10, 5.2), dpi=150)
fig.patch.set_facecolor(SURFACE); ax.set_facecolor(SURFACE)
ys = range(len(rows))[::-1]
vals = [r[1] for r in rows]
ax.barh(list(ys), vals, height=0.55, color=[COL[r[2]] for r in rows], zorder=3)
for y, v in zip(ys, vals):
    ax.text(v + 0.25, y, f"{v:.1f}", va="center", ha="left", fontsize=9, color=INK,
            zorder=5, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=1.5))
ax.axvline(floor, ls="--", lw=1.2, color=INK2, zorder=4)
ax.text(floor + 0.25, len(rows) - 0.35, "DRAM floor (scale pass)", fontsize=8.5,
        color=INK2, va="top", ha="left")
ax.set_yticks(list(ys)); ax.set_yticklabels([r[0] for r in rows], fontsize=9, color=INK)
ax.set_xlabel("ms per fused record", color=INK2)
ax.set_xlim(0, max(vals) * 1.15)
ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
for s in ("top", "right", "left"):
    ax.spines[s].set_visible(False)
ax.spines["bottom"].set_color(GRID)
ax.tick_params(axis="x", colors=INK2, length=0)
ax.tick_params(axis="y", length=0)
ax.set_title(f"Per fused record, n={n} complex64, {threads} threads",
             loc="left", fontsize=12, color=INK)
ax.legend(handles=[Patch(color=COL["native"], label="bluesv native AVX-512"),
                   Patch(color=COL["qsim"], label="qsim-cpu"),
                   Patch(color=COL["floor"], label="DRAM floor")],
          loc="center right", frameon=False, fontsize=9)
fig.tight_layout()
fig.savefig(args.out, facecolor=SURFACE)
print(f"wrote {args.out}")
