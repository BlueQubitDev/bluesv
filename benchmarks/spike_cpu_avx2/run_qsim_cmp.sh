#!/usr/bin/env bash
# Like-for-like end-to-end comparison of bluesv against qsim at equal ISA
# width, on the ADR 0005 e2e points.  Companion to run_all_avx2.sh.
#
#   bash run_qsim_cmp.sh <dir with _native$EXT, _native_avx2$EXT, _native_avx2hb4$EXT>
#
# Rebuild the AVX2 modules with bluesv/cpu/native/build.sh's command line,
# replacing the -mavx512* flags with "-mavx2 -mfma -pthread -mxsave", source
# kernels_avx2.cpp, output _native_avx2$EXT; add
#   -DBLUESV_HB_MAX=4 -D_native_avx2=_native_avx2hb4
# with output _native_avx2hb4$EXT for the HB=4 variant (the -D rename is needed
# because PYBIND11_MODULE(_native_avx2, ...) fixes the PyInit_ symbol and
# e2e_circuit.py loads the module under its file name).  Copy bluesv/cpu/_native$EXT next
# to them.  Each point runs sequentially, one kernel per process:
#   qsim   : kernel {avx512, avx2} x max_fused_gate_size {2, 4}   -> data/e2e_qsim.jsonl
#   bluesv : AVX-512, AVX2 HB=8, AVX2 HB=4 via e2e_circuit.py     -> data/e2e_results_qsimcmp.jsonl
# Then: python compare_qsim.py > data/compare_qsim.txt ; python plot_0005_qsim.py
set -u
S=$(cd "$(dirname "$0")" && pwd); R=$(cd "$S/../.." && pwd); EXT=.cpython-311-x86_64-linux-gnu.so
MODDIR=${1:?dir holding the three _native*.so builds}
THREADS=${THREADS:-20}; REPS=${REPS:-3}
cd "$R"
Q="python $S/e2e_qsim.py"; E="python $S/e2e_circuit.py"
QOUT=$S/data/e2e_qsim.jsonl; BOUT=$S/data/e2e_results_qsimcmp.jsonl
for cfg in "24 20" "28 20" "30 10" "26 20"; do
  set -- $cfg
  for k in avx512 avx2; do for f in 4 2; do
    nice -n 0 $Q --kernel $k --fused $f --n $1 --depth $2 --reps $REPS --threads $THREADS --out $QOUT 2>&1 | grep -v Warning
  done; done
  for m in _native:avx512 _native_avx2:avx2 _native_avx2hb4:avx2hb4; do
    nice -n 0 $E --module $MODDIR/${m%%:*}$EXT --label ${m##*:} --n $1 --depth $2 --dtype complex64 \
        --reps $REPS --threads $THREADS --out $BOUT 2>&1
  done
done
echo QSIM_CMP_DONE
