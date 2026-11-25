#!/usr/bin/env python
"""Join the real-cuStateVec and bluesv api-mode sweeps into one markdown table.

    python compare.py            # full table
    python compare.py --key      # only the headline rows (docs/RESULTS_benchmarks_gpu.md)

Both sweeps run the *same* configs (run_api_baseline.sh / run_api_bluesv.sh), so
rows are matched on the benchmark identity: (benchmark, precision, nqubits,
targets, ncontrols, options).  Bandwidth is recomputed with the suite's own
formula (see summarize.py) rather than read from the log, so the two columns are
computed identically.
"""
import os
import sys

from summarize import PEAK_GBPS, rows

HERE = os.path.dirname(os.path.abspath(__file__))
REAL = os.path.join(HERE, "api", "data")
OURS = os.path.join(HERE, "bluesv_api", "data")

#: the rows quoted in docs/RESULTS_benchmarks_gpu.md -- the uncontrolled target sweep
KEY = {("apply_matrix", 0, "flush=False"), ("apply_generalized_permutation_matrix", 0, "perm=False")}


def key(r):
    return (r["bench"], r["prec"], r["nq"], r["tgt"], r["nc"], r["extra"])


def main():
    only_key = "--key" in sys.argv[1:]
    real = {key(r): r for r in rows(REAL)}
    ours = {key(r): r for r in rows(OURS)}

    out = ["| benchmark | prec | n | targets | nctrl | options | real GB/s | bluesv GB/s | ratio | real GPU t | bluesv GPU t |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    missing = []
    for k in sorted(ours, key=lambda k: (k[0], k[1], k[2], len(k[3]), k[3], k[4])):
        o = ours[k]
        r = real.get(k)
        if r is None:
            missing.append(k)
            continue
        if only_key and not any(o["bench"] == b and o["nc"] == c and f in o["extra"]
                                for b, c, f in KEY):
            continue
        rb, ob = float(r["bw"].lstrip("~")), float(o["bw"].lstrip("~"))
        out.append(
            f"| {o['bench']} | {o['prec']} | {o['nq']} | {o['tgt']} | {o['nc']} | {o['extra']} | "
            f"{rb:.0f} ({rb / PEAK_GBPS * 100:.0f}%) | {ob:.0f} ({ob / PEAK_GBPS * 100:.0f}%) | "
            f"{ob / rb:.2f}x | {r['gpu']:.6f} | {o['gpu']:.6f} |")
    print("\n".join(out))
    for k in missing:
        print(f"<!-- no real-cuStateVec baseline for {k} -->")


if __name__ == "__main__":
    sys.exit(main())
