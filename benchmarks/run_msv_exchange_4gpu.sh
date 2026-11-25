#!/bin/bash
# Non-peer transport measurement: MultiSV(2, 33, C64) on 4 devices
# (64 GiB per device, n=35 total), swap global bit 0 (NVLink) and bit 1
# (host-staged cross pairs), sweeping the staging chunk / ring depth.
#   bash benchmarks/run_msv_exchange_4gpu.sh sweep|final [outfile]
set -u
R=/path/to/bluesv
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH=$R/src:$R
cd "$R"
mode=${1:-sweep}
out=${2:-benchmarks/data/msv_exchange_4gpu_$(date +%Y%m%d)_$mode.txt}
run() { echo "== $*" | tee -a "$out"; python -m bluesv.tools.probe_multigpu --exchange-only --ngpus 4 --transport host --repeats 3 "$@" 2>&1 | tee -a "$out"; }
echo "# $(date -Is) $mode" >> "$out"
case $mode in
  sweep)
    for chunk in 256 512 1024; do for nbuf in 2 3 4; do
      run --chunk-mib $chunk --nbuf $nbuf --l-bits 32
    done; done
    run --chunk-mib 512 --nbuf 3 --l-bits 32 --no-numa
    ;;
  final)
    run   # defaults, all victims (32, 31, 3)
    ;;
  *) run "$@" ;;
esac
echo "done -> $out"
