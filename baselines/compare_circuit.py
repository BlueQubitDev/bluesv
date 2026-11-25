#!/usr/bin/env python
"""Join the qsim-cusv and cirq-bluesv circuit-mode runs into one markdown table.

    python compare_circuit.py [nqubits] [workload,workload,...]

Reads the JSON the suite itself writes (``<cachedir>/data/<benchmark>.json``),
keyed by benchmark and qubit count, and picks the record whose backend name
matches.  ``cpu_post_time`` is written only when the benchmark's ``postProcess`` returned
truthy (_utils.py:372-374) -- for ``simon`` that is the suite's only implicit
correctness gate, so its *presence* is the thing to look at, not its value.
(``qsim-cusv`` never populates ``post_results`` at all, so it never reaches the
gate; see backend_qsim.py's ``post_res = None # TODO``.)

``nfused`` *is* part of the config hash, so several qsim-cusv records can live
under the same qubit count (the suite's default for it is 2; qsimcirq's own
default is 4).  We report the **fastest** one -- the strongest baseline the
suite offers -- and print which cap that was next to the time.  ``ops`` is our
own ``apply_matrix`` call count, i.e. the *fused* one since F1.
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OURS = os.path.join(HERE, "bluesv_circuit", "data")
REAL = os.path.join(HERE, "circuit", "data")
ORDER = ["qft", "iqft", "ghz", "simon", "hidden_shift", "qaoa", "qpe",
         "quantum_volume", "random"]


def load(data_dir, benchmark, nqubits, backend):
    """The matching record with the smallest ``gpu_time`` (see the nfused note)."""
    path = os.path.join(data_dir, f"{benchmark}.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        full = json.load(f)
    hits = [rec for rec in full.get(str(nqubits), {}).values()
            if rec.get("backend", {}).get("name") == backend]
    return min(hits, key=lambda rec: rec["gpu_time"]) if hits else None


def main():
    nq = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    order = sys.argv[2].split(",") if len(sys.argv) > 2 else ORDER
    out = ["| workload | ops | qsim-cusv GPU t (s) | cirq-bluesv GPU t (s) | ratio | post-process |",
           "|---|---|---|---|---|---|"]
    for b in order:
        o = load(OURS, b, nq, "cirq-bluesv")
        r = load(REAL, b, nq, "qsim-cusv")
        if o is None:
            out.append(f"| {b} | - | - | MISSING | - | - |")
            continue
        ratio = f"{o['gpu_time'] / r['gpu_time']:.2f}x" if r else "-"
        real = (f"{r['gpu_time']:.6f} (nfused {r['backend']['nfused']})"
                if r else "-")
        post = ("PASS" if o.get("cpu_post_time") is not None
                else "n/a (benchmark has no postProcess)")
        out.append(f"| {b} | {o.get('nops', '-')} | {real} | {o['gpu_time']:.6f} | "
                   f"{ratio} | {post} |")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
