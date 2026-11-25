#!/usr/bin/env python
"""Turn ``benchmarks/data/randcirc_mem.json`` into the markdown of
``docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md``.

    python benchmarks/summarize_randcirc_mem.py \
        benchmarks/data/randcirc_mem.json > docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md

Two questions, one table each:

* **Is peak device memory exactly one state vector?**  Peak is depth-independent
  by construction, so the per-``n`` number is the median over depths and the
  spread across depths is reported as a sanity column.  A least-squares fit of
  ``peak = a * 2**n * amp_bytes + c`` over the large-``n`` points (where the
  vector dwarfs the constant) gives the slope ``a`` -- ``a = 1`` means one
  vector, ``a = 2`` means the simulator double-buffers -- and ``c``, the
  fixed cost of the library (contexts, workspaces, loaded kernel modules).
  Only n >= 22 is fitted: below that the constant is bigger than the vector and
  the slope is unidentifiable.
* **How fast?**  Best-of-repeats wall clock per point, and the ratio.

Nothing here re-runs anything; it is a pure function of the JSON.
"""
import json
import math
import sys
from collections import defaultdict

FIT_MIN_N = 22


def gib(x):
    return x / 2 ** 30


def mib(x):
    return x / 2 ** 20


def fit(points):
    """Least squares ``y = a*x + c`` over ``(x, y)``; returns (a, c, r2)."""
    n = len(points)
    if n < 2:
        return float("nan"), float("nan"), float("nan")
    sx = sum(x for x, _ in points)
    sy = sum(y for _, y in points)
    sxx = sum(x * x for x, _ in points)
    sxy = sum(x * y for x, y in points)
    den = n * sxx - sx * sx
    if den == 0:
        return float("nan"), float("nan"), float("nan")
    a = (n * sxy - sx * sy) / den
    c = (sy - a * sx) / n
    ybar = sy / n
    ss_tot = sum((y - ybar) ** 2 for _, y in points)
    ss_res = sum((y - (a * x + c)) ** 2 for x, y in points)
    r2 = 1.0 - ss_res / ss_tot if ss_tot else float("nan")
    return a, c, r2


def median(xs):
    xs = sorted(xs)
    m = len(xs) // 2
    return xs[m] if len(xs) % 2 else 0.5 * (xs[m - 1] + xs[m])


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "benchmarks/data/randcirc_mem.json"
    with open(path) as fh:
        blob = json.load(fh)
    res = [r for r in blob["results"] if r.get("status") == "ok"]
    machine = blob.get("machine", {})
    cfg = blob.get("config", {})

    print("# bluesv vs qsim-cuStateVec: peak GPU memory on random circuits\n")
    print(f"Source: `{path}` "
          f"({len(blob['results'])} points, {len(res)} ran).  "
          f"Machine: {machine.get('name')}, {machine.get('sms')} SMs, "
          f"{gib(machine.get('total_bytes', 0)):.1f} GiB; an empty CUDA context "
          f"costs {mib(machine.get('context_bytes', 0)):.0f} MiB, which is "
          f"subtracted from every peak below.\n")
    print(f"Circuits: {cfg.get('depths')} depth units of "
          f"(U3 on every qubit + brickwork CZ), seed {cfg.get('seed')}, "
          f"n = {cfg.get('nqubits')}, best of {cfg.get('repeats')}.\n")

    # ------------------------------------------------------------ correctness
    print("## Correctness\n")
    print("| bluesv dtype | vs | n | depth | fidelity | max abs delta | "
          "bluesv norm | qsim norm |")
    print("|---|---|---|---|---|---|---|---|")
    for c in blob.get("checks", []):
        if c.get("status") != "ok":
            print(f"| {c.get('bluesv_dtype')} | qsim-cusv | - | - | "
                  f"FAILED: {c.get('error')} | | | |")
            continue
        print(f"| {c['bluesv_dtype']} | qsim-cusv/complex64 | {c['nqubits']} | "
              f"{c['depth']} | {c['fidelity']:.12f} | {c['max_abs_delta']:.2e} | "
              f"{c['bluesv_norm']:.9f} | {c['qsim_norm']:.9f} |")
    print()

    # ---------------------------------------------------------------- memory
    keys = sorted({(r["backend"], r["dtype"]) for r in res})
    print("## Peak GPU memory vs the single-state-vector floor\n")
    print("`peak` is device-wide `total - free` at its maximum during the run, "
          "minus the idle-context baseline; `theory` is `2**n * amp_bytes`.\n")
    print("| backend | dtype | n | theory | peak (median over depths) | "
          "spread over depths | overhead | ratio |")
    print("|---|---|---|---|---|---|---|---|")
    by_key_n = defaultdict(list)
    for r in res:
        by_key_n[(r["backend"], r["dtype"], r["nqubits"])].append(r)
    fits = {}
    for backend, dtype in keys:
        pts = []
        for n in sorted({r["nqubits"] for r in res
                         if (r["backend"], r["dtype"]) == (backend, dtype)}):
            rs = by_key_n[(backend, dtype, n)]
            peaks = [x["peak_alloc_bytes"] for x in rs]
            med = median(peaks)
            theory = rs[0]["theoretical_bytes"]
            print(f"| {backend} | {dtype} | {n} | {gib(theory):.4f} GiB | "
                  f"{gib(med):.4f} GiB | "
                  f"{mib(max(peaks) - min(peaks)):.1f} MiB | "
                  f"{mib(med - theory):+.1f} MiB | {med / theory:.4f} |")
            pts.append((n, theory, med))
        fits[(backend, dtype)] = pts
    print()

    print("### Fit `peak = a * 2**n * amp_bytes + c`, n >= "
          f"{FIT_MIN_N}\n")
    print("| backend | dtype | slope a | intercept c | R^2 | verdict |")
    print("|---|---|---|---|---|---|")
    for backend, dtype in keys:
        pts = [(t, m) for n, t, m in fits[(backend, dtype)] if n >= FIT_MIN_N]
        a, c, r2 = fit(pts)
        if math.isnan(a):
            verdict = "not enough large-n points to fit"
        elif abs(a - 1.0) < 0.01:
            verdict = "**exactly one state vector**"
        elif abs(a - 2.0) < 0.05:
            verdict = "**two state vectors** (double-buffered)"
        else:
            verdict = f"{a:.3f} state vectors"
        print(f"| {backend} | {dtype} | {a:.5f} | {mib(c):+.1f} MiB | "
              f"{r2:.6f} | {verdict} |")
    print()

    # ---------------------------------------------------------------- timing
    print("## Wall clock (best of repeats, seconds)\n")
    ns = sorted({r["nqubits"] for r in res})
    depths = sorted({r["depth"] for r in res})
    print("| n | depth | " + " | ".join(f"{b}/{d}" for b, d in keys)
          + " | bluesv c64 / qsim |")
    print("|---" * (len(keys) + 3) + "|")
    lookup = {(r["backend"], r["dtype"], r["nqubits"], r["depth"]): r
              for r in res}
    for n in ns:
        for d in depths:
            cells = []
            for backend, dtype in keys:
                r = lookup.get((backend, dtype, n, d))
                cells.append(f"{r['best_s']:.4f}" if r else "-")
            b = lookup.get(("bluesv", "complex64", n, d))
            q = lookup.get(("qsim-cusv", "complex64", n, d))
            ratio = (f"{b['best_s'] / q['best_s']:.2f}x"
                     if b and q and q["best_s"] else "-")
            print(f"| {n} | {d} | " + " | ".join(cells) + f" | {ratio} |")
    print()

    # --------------------------------------------------------------- skipped
    skipped = [r for r in blob["results"] if r.get("status") != "ok"]
    if skipped:
        print("## Points that did not run\n")
        print("| backend | dtype | points | status | reason |")
        print("|---|---|---|---|---|")
        # a whole backend x dtype being unavailable is one fact, not 28 rows
        groups = defaultdict(list)
        for r in skipped:
            groups[(r.get("backend"), r.get("dtype"), r.get("status"),
                    str(r.get("reason") or r.get("error"))[:200])].append(
                        (r.get("nqubits"), r.get("depth")))
        for (backend, dtype, status, why), pts in groups.items():
            ns = sorted({p[0] for p in pts})
            ds = sorted({p[1] for p in pts})
            print(f"| {backend} | {dtype} | {len(pts)} (n={ns}, depth={ds}) | "
                  f"{status} | {why} |")
        print()


if __name__ == "__main__":
    main()
