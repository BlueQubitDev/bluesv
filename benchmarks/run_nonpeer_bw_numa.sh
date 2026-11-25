#!/bin/bash
# NUMA placement of the pinned staging chunks.
# set_mempolicy is forbidden in the container, so placement is done by CPU
# affinity around cudaHostAlloc (probe_nonpeer_bw.py --numa).
set -u
R=/path/to/bluesv
cd "$R" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH="$R/src:$R"
P="python src/bluesv/tools/probe_nonpeer_bw.py --size-gib 4 --chunks-mib 1024 --pairs 0,2 1,3 --nv-pair none --methods staged"
D=benchmarks/data
for m in src dst 0 2; do
    $P --numa $m --loopback > $D/nonpeer_bw_4gib_numa_$m.txt 2>&1
done
$P --numa src --nbuf 4 --chunks-mib 256,1024 > $D/nonpeer_bw_4gib_numa_src_nbuf4.txt 2>&1
python src/bluesv/tools/probe_nonpeer_bw.py --size-gib 32 --chunks-mib 1024 --pairs 0,2 1,3 \
    --nv-pair none --methods staged,memcpypeer --numa src > $D/nonpeer_bw_32gib_numa_src.txt 2>&1
python benchmarks/probe_hostcopy.py > $D/nonpeer_bw_hostcopy.txt 2>&1
echo ALL DONE
