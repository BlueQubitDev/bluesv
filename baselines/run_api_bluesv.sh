#!/usr/bin/env bash
# The SAME api-mode sweep as run_api_baseline.sh, but with `cuquantum.custatevec`
# interposed by bluesv (plan section 6b / C2).  The benchmark package is completely
# unmodified; `python -m bluesv.shim.bench` installs the shadow module before the
# suite is imported and then calls the suite's own entry point.
#
# Usage: bash run_api_bluesv.sh
# Results: ./bluesv_api/data/*.json  and  ./bluesv_api/logs/*.log
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
OUT="$HERE/bluesv_api"
LOGS="$OUT/logs"
mkdir -p "$OUT" "$LOGS"
cd "$OUT" || exit 1
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

NQ=30
run() {  # run <logname> <args...>
  local name="$1"; shift
  echo "=== $name :: $* ==="
  python -m bluesv.shim.bench api -v --cachedir "$OUT" "$@" 2>&1 \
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

# controlled cases (explicit index lists -- see NOTES section G.2)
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

# target-bit placement (low bits vs high bits) and the >=6-target path
for t in "0,1,2,3,4" "25,26,27,28,29" "0,1,2,3,4,5"; do
  for prec in single double; do
    run "apply_matrix_${prec}_n${NQ}_tgt$(echo "$t" | tr ',' '-')" \
        --benchmark apply_matrix --precision "$prec" --nqubits $NQ --targets "$t"
  done
done

echo "ALL DONE"
