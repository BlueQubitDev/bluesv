#!/bin/bash
# Full CPU sweep for docs/RESULTS_randcirc_mem_cpu.md (bluesv-ref, bluesv-cpu,
# qsim-cpu).  Meant to run detached from any directory, so it cds to the repo
# explicitly (edit the path below).  Extra flags are appended, and
# argparse keeps the last occurrence, so callers can override any default,
# e.g. `... run_randcirc_mem_cpu_sweep.sh --backends bluesv-cpu --out ...`.
set -euo pipefail
cd /path/to/bluesv
PYTHONPATH=src:. exec python benchmarks/randcirc_mem_cpu.py \
    --nqubits 10 14 18 22 26 28 30 --depths 10 30 --repeats 2 \
    --ref-max-nqubits 28 --timeout 7200 \
    --out benchmarks/data/randcirc_mem_cpu.json "$@"
