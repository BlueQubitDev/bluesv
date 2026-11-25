#!/usr/bin/env python
"""Turn the api-mode JSON dumps in ./api/data/ into a markdown table.

Effective bandwidth is recomputed with the *same* formula the suite uses in its debug
log (apply_matrix.py:132, apply_gen_perm_matrix.py:144):

    mem_access = 2**(nqubits - ncontrols) * 2 * itemsize(dtype_sv)   # read + write
    BW         = mem_access / gpu_time

For cusv_sampler the suite reports no bandwidth (gpu_time is the *sum* of the
sampler_preprocess and sampler_sample averages), so the BW column is the
one-pass-over-the-SV figure 2**nqubits * itemsize / gpu_time, marked with "~".
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "api", "data")
ITEMSIZE = {"single": 8, "double": 16}
PEAK_GBPS = 1935.0  # A100 80GB PCIe theoretical HBM2e peak


def rows(DATA=DATA):
    """Yield one dict per recorded api-mode run under ``DATA``.

    ``DATA`` defaults to the real-cuStateVec baseline; pass
    ``baselines/bluesv_api/data`` for the shimmed bluesv run (they share a
    schema, which is what makes ``compare.py`` a straight join).
    """
    for fn in sorted(os.listdir(DATA)):
        if not fn.endswith(".json"):
            continue
        with open(os.path.join(DATA, fn)) as f:
            full = json.load(f)
        for nq, cfgs in full.items():
            for _, d in cfgs.items():
                api = d["api"]
                nq_i = int(nq)
                prec = api["precision"]
                it = ITEMSIZE[prec]
                gpu = d["gpu_time"]
                cpu = d["cpu_time"]
                name = api["name"]
                nc = len(api.get("controls", ()) or ())
                nt = len(api.get("targets", ()) or ())
                if name == "cusv_sampler":
                    bw = (2.0 ** nq_i) * it / gpu * 1e-9
                    bw_s = f"~{bw:.0f}"
                    tgt = "-"
                    extra = (f"nshots={api['nshots']}, "
                             f"bit_ordering_len={len(api['bit_ordering'])}, "
                             f"order={api['output_order']}")
                else:
                    bw = (2.0 ** (nq_i - nc)) * 2.0 * it / gpu * 1e-9
                    bw_s = f"{bw:.0f}"
                    t = api["targets"]
                    tgt = f"{t[0]}..{t[-1]}" if len(t) > 1 else f"{t[0]}"
                    if name == "apply_matrix":
                        extra = (f"layout={api['layout']}, adjoint={api['adjoint']}, "
                                 f"mat@{api['location']}, flush={api['flush_cache']}")
                    else:
                        extra = (f"diag={api['has_diag']}@{api['location_diag']}, "
                                 f"perm={bool(api['perm_table'])}, adjoint={api['adjoint']}")
                yield dict(bench=name, prec=prec, nq=nq_i, nt=nt, nc=nc, tgt=tgt,
                           cpu=cpu, gpu=gpu, bw=bw_s, pk=bw / PEAK_GBPS * 100, extra=extra)


def main():
    data = sys.argv[1] if len(sys.argv) > 1 else DATA
    rs = sorted(rows(data), key=lambda r: (r["bench"], r["prec"], r["nq"], r["nt"], r["tgt"], r["extra"]))
    out = ["| benchmark | precision | nqubits | ntargets | targets | ncontrols | CPU t (s) | GPU t (s) | GB/s | % peak | options |",
           "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rs:
        out.append(f"| {r['bench']} | {r['prec']} | {r['nq']} | {r['nt']} | {r['tgt']} | {r['nc']} | "
                   f"{r['cpu']:.3e} | {r['gpu']:.6f} | {r['bw']} | {r['pk']:.0f}% | {r['extra']} |")
    print("\n".join(out))


if __name__ == "__main__":
    sys.exit(main())
