#!/usr/bin/env bash
set -u
S=$(cd "$(dirname "$0")" && pwd); R=/path/to/bluesv; EXT=.cpython-311-x86_64-linux-gnu.so
cd $R
B="python $S/bench_native.py"
$B --module $S/_native_avx2$EXT --label avx2 --dtype complex64 --n 20 22 24 26 28 29 30 --threads 20 --reps 5 > $S/sweep_avx2_c64.txt 2>&1
$B --module $S/_native_avx2$EXT --label avx2_c128 --dtype complex128 --n 20 22 24 26 28 29 30 --threads 20 --reps 5 > $S/sweep_avx2_c128.txt 2>&1
$B --module $S/_native_avx2$EXT --label avx2_scaling_n28 --dtype complex64 --n 28 --threads 1 2 4 10 20 --reps 3 > $S/scaling_avx2_n28.txt 2>&1
$B --module $S/_native_avx2$EXT --label avx2_scaling_n30 --dtype complex64 --n 30 --threads 1 2 4 10 20 --reps 3 > $S/scaling_avx2_n30.txt 2>&1
$B --module $S/_native_avx2hb4$EXT --label avx2hb4 --dtype complex64 --n 24 28 30 --threads 20 --reps 5 > $S/sweep_avx2hb4_c64.txt 2>&1
$B --module $S/_native_avx2hb4$EXT --label avx2hb4_c128 --dtype complex128 --n 28 30 --threads 20 --reps 5 > $S/sweep_avx2hb4_c128.txt 2>&1
$B --module $S/_native_avx2hb4$EXT --label avx2hb4_scaling_n30 --dtype complex64 --n 30 --threads 1 2 4 10 20 --reps 3 > $S/scaling_avx2hb4_n30.txt 2>&1
echo MICRO_DONE
E="python $S/e2e_circuit.py"
for cfg in "24 20 complex64 3" "28 20 complex64 3" "30 10 complex64 3" "28 20 complex128 2"; do
  set -- $cfg
  for m in _native:avx512 _native_avx2:avx2 _native_avx2hb4:avx2hb4; do
    $E --module $S/${m%%:*}$EXT --label ${m##*:} --n $1 --depth $2 --dtype $3 --reps $4 2>&1 | tee -a $S/e2e_log.txt
  done
done
echo ALL_DONE

# --- like-for-like comparison against qsim at equal ISA width (ADR 0005 follow-up) ---
# Runs the ADR's e2e points (24/20, 28/20, 30/10, plus 26/20) for qsim (kernel
# {avx512, avx2} x max_fused_gate_size {2, 4}, e2e_qsim.py) and bluesv (AVX-512,
# AVX2 HB=8, AVX2 HB=4, e2e_circuit.py) into data/e2e_qsim.jsonl and
# data/e2e_results_qsimcmp.jsonl, then the ratios and the figure.  The module
# dir must hold _native$EXT, _native_avx2$EXT and _native_avx2hb4$EXT (build
# recipe in run_qsim_cmp.sh; note the HB=4 build needs
# -D_native_avx2=_native_avx2hb4 so its PyInit_ symbol matches the file name).
# bash $S/run_qsim_cmp.sh $S && python $S/compare_qsim.py && python $S/plot_0005_qsim.py
