#!/bin/bash
# Cross-pair (no-P2P) bandwidth sweep on the 4x A100 box.
# Run on the box, detached:  nohup bash <repo>/benchmarks/run_nonpeer_bw.sh &
# Results land in benchmarks/data/nonpeer_bw_<label>.txt (steps run serially
# so they never share the GPUs).
set -u
R=/path/to/bluesv
cd "$R" || exit 1
export CUDA_DEVICE_ORDER=PCI_BUS_ID PYTHONPATH="$R/src:$R"
P="python src/bluesv/tools/probe_nonpeer_bw.py"
D=benchmarks/data

python benchmarks/probe_pinned_cap.py > $D/nonpeer_bw_pinned_cap.txt 2>&1

$P --size-gib 4 --chunks-mib 256,1024,2048 --pairs 0,2 1,3 --nv-pair 0,1 --loopback \
    > $D/nonpeer_bw_4gib.txt 2>&1

# NUMA placement (pair 0,2: GPU0 on node 0, GPU2 on node 2), staged only
for spec in "0:--membind=0 --cpunodebind=0" "2:--membind=2 --cpunodebind=2" \
            "1:--membind=1 --cpunodebind=1" "all:--interleave=all"; do
    lbl=${spec%%:*}; opt=${spec#*:}
    numactl $opt $P --size-gib 4 --chunks-mib 1024 --pairs 0,2 1,3 --nv-pair '' \
        --methods staged > $D/nonpeer_bw_4gib_numa${lbl}.txt 2>&1
done

$P --size-gib 32 --chunks-mib 1024,2048 --pairs 0,2 1,3 --nv-pair 0,1 \
    --methods staged,memcpypeer,peer > $D/nonpeer_bw_32gib.txt 2>&1
echo ALL DONE
