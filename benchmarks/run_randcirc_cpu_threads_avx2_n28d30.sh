#!/usr/bin/env bash
# Addendum to run_randcirc_cpu_threads_avx2.sh: n=28 d=30 at 10 and 20
# threads only, same AVX2 pinning.  Run detached:
#   nohup bash <path to this file> &
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH=src:.
python benchmarks/randcirc_mem_cpu.py \
    --nqubits 28 --depths 30 \
    --threads 10 20 \
    --backends bluesv-cpu qsim-cpu \
    --bluesv-isa avx2 --qsim-kernel avx2 \
    --repeats 3 --no-check \
    --out benchmarks/data/randcirc_cpu_threads_avx2_n28d30.json
