#!/usr/bin/env bash
# Circuit-mode sweep of nv cuquantum-benchmarks 0.3.2 (plan C3, and F-C3 of
# docs/decisions/0002-cirq-gate-fusion.md): run the same workloads at the same qubit count
# through qsim's cuStateVec backend and through ours, into two cache
# directories, so `compare_circuit.py` can join them by config hash.
#
# The suite writes one record per (nqubits, sim_config_hash), and the fusion cap
# is *not* part of that hash (it arrives via BLUESV_FUSION, which the suite knows
# nothing about) -- so a cap sweep must use a different OURS directory per cap,
# or it overwrites itself.
#
# Usage:
#   bash run_circuit.sh                                   # 9 workloads, n=20, both backends
#   NQ=30 WORKLOADS="qft qaoa quantum_volume random" bash run_circuit.sh
#   BACKENDS=cirq-bluesv BLUESV_FUSION=5 OURS=/tmp/cap5 bash run_circuit.sh
#   BACKENDS=qsim-cusv EXTRA="--nfused 4" LOGTAG=_f4 bash run_circuit.sh
#
# EXTRA is appended to the suite's own argv -- notably `--nfused N`, qsim's
# fusion cap, which the suite defaults to 2 for qsim-cusv while qsimcirq's own
# default is 4; LOGTAG keeps such a variant's log from overwriting the plain
# one.  `--nfused` *is* part of the config hash, so the records coexist.
#
# Results: $OURS/data/*.json + $OURS/logs/*.log   (cirq-bluesv)
#          $REAL/data/*.json + $REAL/logs/*.log   (qsim-cusv)
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
CQB="${CQB:-$HOME/.local/bin/cuquantum-benchmarks}"
NQ="${NQ:-20}"
WORKLOADS="${WORKLOADS:-qft iqft ghz simon hidden_shift qaoa qpe quantum_volume random}"
BACKENDS="${BACKENDS:-qsim-cusv cirq-bluesv}"
OURS="${OURS:-$HERE/bluesv_circuit}"
REAL="${REAL:-$HERE/circuit}"
EXTRA="${EXTRA:-}"
LOGTAG="${LOGTAG:-}"
# the vendored backend imports bluesv, and the suite runs from the cache dir
export PYTHONPATH="$REPO/src${PYTHONPATH:+:$PYTHONPATH}"

for backend in $BACKENDS; do
  case "$backend" in
    cirq-bluesv) OUT="$OURS" ;;
    *)           OUT="$REAL" ;;
  esac
  mkdir -p "$OUT/logs"
  cd "$OUT" || exit 1
  for b in $WORKLOADS; do
    name="${b}_n${NQ}${LOGTAG}"
    echo "=== $backend :: $name (BLUESV_FUSION=${BLUESV_FUSION:-default}) ==="
    # shellcheck disable=SC2086  -- EXTRA is a word list on purpose
    "$CQB" circuit --frontend cirq --backend "$backend" --ngpus 1 \
        --nqubits "$NQ" --benchmark "$b" --cachedir "$OUT" $EXTRA 2>&1 \
      | grep -v -E "UserWarning|warnings\.warn" \
      | tee "$OUT/logs/$name.log" \
      | grep -E "lowered|Averaged elapsed|Traceback|Error"
  done
done

echo "ALL DONE"
