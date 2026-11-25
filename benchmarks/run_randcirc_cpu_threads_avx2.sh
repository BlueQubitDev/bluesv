#!/usr/bin/env bash
# Thread-count sweep of bluesv-cpu vs qsim-cpu, both pinned to their AVX2
# kernels (docs/RESULTS_randcirc_mem_native_cpu.md was AVX-512 at 20 threads).
# Run detached from the bluesv checkout:
#   nohup bash benchmarks/run_randcirc_cpu_threads_avx2.sh &
# Nothing else may run on the box while this times.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
python benchmarks/randcirc_mem_cpu.py \
    --nqubits 24 26 28 --depths 10 \
    --threads 1 2 4 8 10 16 20 \
    --backends bluesv-cpu qsim-cpu \
    --bluesv-isa avx2 --qsim-kernel avx2 \
    --repeats 3 \
    --out benchmarks/data/randcirc_cpu_threads_avx2.json
