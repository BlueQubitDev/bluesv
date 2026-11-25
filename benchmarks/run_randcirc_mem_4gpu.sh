#!/usr/bin/env bash
# M6d sweeps on the 4x A100-80GB box.  Run from the repo root:
#   bash benchmarks/run_randcirc_mem_4gpu.sh a   # bluesv on 4 GPUs, n=26..35
#   bash benchmarks/run_randcirc_mem_4gpu.sh b   # same-box 2-GPU reference
#                                                # (devices 0,1 = NVLink pair),
#                                                # bluesv + qsim-cusv, n<=34
#   bash benchmarks/run_randcirc_mem_4gpu.sh b-qsim
#       qsim-cusv only, devices 0,1, with hold_gpu_contexts.py keeping
#       devices 2,3 open: qsim's multi-GPU backend re-initialises every
#       *idle* GPU in the box on each call when persistence mode is off
#       (~15 s per call), so the
#       plain `b` run's qsim points are only valid while something else
#       holds the other pair.
# Both pin enumeration to nvidia-smi order; B restricts the visible devices
# to the NV12 pair so ngpus=2 never lands on a cross-pair (PCIe) pairing.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH="$PWD/src:$PWD"
DATE=${DATE:-20260917}
case "${1:-a}" in
  a)
    OUT=benchmarks/data/randcirc_mem_4gpu_${DATE}.json
    python benchmarks/randcirc_mem_bluesv_vs_qsim.py --ngpus 4 --backends bluesv \
      --nqubits 26 28 30 32 34 35 --depths 10 30 50 100 --no-check \
      --out "$OUT" 2>&1 | tee "${OUT%.json}.log"
    ;;
  b)
    OUT=benchmarks/data/randcirc_mem_2gpu_samebox_${DATE}.json
    CUDA_VISIBLE_DEVICES=0,1 python benchmarks/randcirc_mem_bluesv_vs_qsim.py \
      --ngpus 2 --backends bluesv qsim-cusv \
      --nqubits 26 28 30 32 34 --depths 10 30 50 100 --no-check \
      --out "$OUT" 2>&1 | tee "${OUT%.json}.log"
    ;;
  b-qsim)
    OUT=benchmarks/data/randcirc_mem_2gpu_samebox_qsim_${DATE}.json
    CUDA_VISIBLE_DEVICES=2,3 python benchmarks/hold_gpu_contexts.py 3600 &
    HOLDER=$!
    trap 'kill $HOLDER 2>/dev/null' EXIT
    sleep 25
    CUDA_VISIBLE_DEVICES=0,1 python benchmarks/randcirc_mem_bluesv_vs_qsim.py \
      --ngpus 2 --backends qsim-cusv \
      --nqubits 26 28 30 32 34 --depths 10 30 50 100 --no-check \
      --out "$OUT" 2>&1 | tee "${OUT%.json}.log"
    ;;
  *) echo "usage: $0 a|b|b-qsim" >&2; exit 2 ;;
esac
