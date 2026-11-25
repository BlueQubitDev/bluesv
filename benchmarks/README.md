# benchmarks/

Standalone benchmarks that don't go through NVIDIA's `cuquantum_benchmarks`
suite — a real workload (QAOA) at the largest qubit count an 80 GB A100 fits,
where the state vector is big enough that per-call host overhead stops mattering
and the kernels are actually being measured.

Run them from the repo root (the directory containing `pyproject.toml`):

```bash
PYTHONPATH=src:. python benchmarks/qaoa_vs_qsim.py --nqubits 30 --p 5
PYTHONPATH=src:.:benchmarks python benchmarks/qaoa_vs_custatevec.py --nqubits 30 --p 5
PYTHONPATH=src:. python benchmarks/randcirc_mem_bluesv_vs_qsim.py \
    --out benchmarks/data/randcirc_mem.json
python benchmarks/summarize_randcirc_mem.py benchmarks/data/randcirc_mem.json
```

| script | compares | answers |
| --- | --- | --- |
| `qaoa_vs_qsim.py` | `bluesv.gpu` vs qsim's cuStateVec backend (`gpu_mode=1`), one Cirq circuit into two simulators | what a user gets end to end — and it is a *fusion* comparison, because qsim fuses and bluesv does not |
| `qaoa_vs_custatevec.py` | `bluesv.gpu` vs NVIDIA's cuStateVec on the **identical** compiled op list, no fusion on either side | kernel and dispatch quality, with nothing else in the way |
| `randcirc_mem_bluesv_vs_qsim.py` | the same two simulators' **peak device memory** over an n × depth grid of random U3 + brickwork-CZ circuits, one fresh process per point | whether each backend holds exactly one state vector (`2**n * amp_bytes`) or silently double-buffers, plus what the fixed per-library cost is |

Read the first two as a pair: the first shows bluesv losing 8.2x, the second
shows why that is entirely fusion and not the kernels (1.01x). The third asks a
different question — headroom, not speed — and reports wall clock only as a
secondary column. Results and the full write-up are in
`../docs/RESULTS_benchmarks_gpu.md` and `../docs/RESULTS_bluesv_vs_qsimcusv_memory_gpu.md`.

The two QAOA scripts take `--nqubits/--p/--repeats/--nsamples`; both check
agreement on a fixed random set of amplitudes, mapping Cirq's big-endian basis
index onto bluesv's little-endian one. The memory sweep takes
`--nqubits/--depths/--backends/--dtypes/--repeats/--seed/--out` and does the
same agreement check as a full-state fidelity at n=10 before it sweeps.

`data/` holds the JSON records and console logs and is **not committed** —
regenerate it by rerunning.

`plot_randcirc_mem.py` turns the same JSON into four PNGs under `data/plots/`
(also not committed), and `../docs/REPORT_RANDCIRC_MEMORY_GPU.md` explains
them.
