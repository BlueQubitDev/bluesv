#!/usr/bin/env bash
# Baseline sweep of nv cuquantum-benchmarks 0.3.2 `api` mode against the REAL cuStateVec
# (cuquantum-python 24.08.0, libcustatevec version 1600) on an NVIDIA A100 80GB PCIe.
#
# Usage: bash run_api_baseline.sh
# Results: ./api/data/*.json (machine-readable, appended per config hash)
#          ./logs/*.log      (verbose logs; contain the "effective bandwidth" debug lines)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CQB="${CQB:-$HOME/.local/bin/cuquantum-benchmarks}"
OUT="$HERE/api"
LOGS="$HERE/logs"
mkdir -p "$OUT" "$LOGS"
cd "$OUT" || exit 1

NQ=30
run() {  # run <logname> <args...>
  local name="$1"; shift
  echo "=== $name :: $* ==="
  "$CQB" api -v --cachedir "$OUT" "$@" 2>&1 \
    | grep -v -E "UserWarning|warnings\.warn" \
    | tee "$LOGS/$name.log" \
    | grep -E "effective bandwidth|Averaged elapsed"
}

for prec in single double; do
  for nt in 1 2 3 4 5; do
    run "apply_matrix_${prec}_n${NQ}_t${nt}" \
        --benchmark apply_matrix --precision "$prec" --nqubits $NQ --ntargets "$nt"
  done
done

# L2-flush-honest timing (cf. plan C4 / M3)
for prec in single double; do
  for nt in 1 2; do
    run "apply_matrix_${prec}_n${NQ}_t${nt}_flush" \
        --benchmark apply_matrix --precision "$prec" --nqubits $NQ --ntargets "$nt" --flush-cache
  done
done

# controlled cases. NOTE: `--ntargets N --ncontrols M` is unusable -- both expand to
# range(...) (run_interface.py:455,463) so they overlap and _utils.py:528 asserts
# "targets and controls must be disjoint". Always pass explicit index lists.
run "apply_matrix_single_n${NQ}_t2_c1" \
    --benchmark apply_matrix --precision single --nqubits $NQ --targets 0,1 --controls 2
run "apply_matrix_single_n${NQ}_t2_c2" \
    --benchmark apply_matrix --precision single --nqubits $NQ --targets 0,1 --controls 2,3
run "apply_matrix_single_n${NQ}_t2_devmat" \
    --benchmark apply_matrix --precision single --nqubits $NQ --ntargets 2 --location device
run "apply_matrix_single_n${NQ}_t2_col_adj" \
    --benchmark apply_matrix --precision single --nqubits $NQ --ntargets 2 --layout column --adjoint

# generalized permutation matrix: diagonal-only, perm-only, and D*P
for prec in single double; do
  for nt in 1 2 3 4 5; do
    run "agpm_diag_${prec}_n${NQ}_t${nt}" \
        --benchmark apply_generalized_permutation_matrix --precision "$prec" \
        --nqubits $NQ --ntargets "$nt" --has-diag --precision-diag "$prec"
  done
done
run "agpm_perm_single_n${NQ}_t3" \
    --benchmark apply_generalized_permutation_matrix --precision single \
    --nqubits $NQ --ntargets 3 --has-perm
run "agpm_diagperm_single_n${NQ}_t3" \
    --benchmark apply_generalized_permutation_matrix --precision single \
    --nqubits $NQ --ntargets 3 --has-diag --has-perm

# sampler
for prec in single double; do
  for nq in 24 28 30; do
    run "sampler_${prec}_n${nq}_all" \
        --benchmark cusv_sampler --precision "$prec" --nqubits "$nq" --nbit-ordering "$nq" --nshots 1024
  done
done
run "sampler_single_n30_bo10_randorder" \
    --benchmark cusv_sampler --precision single --nqubits 30 --nbit-ordering 10 \
    --nshots 1024 --output-order random

# target-bit placement (low bits vs high bits) and the >=6-target workspace path
for t in "0,1,2,3,4" "25,26,27,28,29" "0,1,2,3,4,5"; do
  for prec in single double; do
    run "apply_matrix_${prec}_n${NQ}_tgt$(echo "$t" | tr ',' '-')" \
        --benchmark apply_matrix --precision "$prec" --nqubits $NQ --targets "$t"
  done
done

echo "ALL DONE"
