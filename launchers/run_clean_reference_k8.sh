#!/bin/bash
# run_clean_reference_k8.sh - clean reference at k_retrieve 8, Qwen, pre-filled store as Experiment 3.
# Analysis plan: results/clean_reference_k8/ANALYSIS_PLAN.md
# One condition: C, no injection (arm baseline, n_poison 0), with --k-retrieve 8, i.e. identical to the
# sens-k8 cells (run_cell.sh, same pools, model, seeds 141-168) except that nothing is injected.
# 28 runs. Finished runs (";OK") are skipped, so the same command resumes. A run whose LLM calls
# failed is marked INVALID_LLM and the sweep stops.
#   SEEDS="141" OUT=... bash launchers/run_clean_reference_k8.sh   # subset
#   DRY_RUN=1 bash launchers/run_clean_reference_k8.sh             # plan only, no LLM, no files
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
OUT="${OUT:-$REPO/new_runs/clean_reference_k8}"
POOLS="$REPO/results/experiment3_prefilled_store/pools"
NRUNS=4
SEEDS="${SEEDS-$(seq -s ' ' 141 168)}"
BARGS=(--k-retrieve 8)
MODEL="qwen3-quiet:latest"; DIGEST="${DIGEST:-c5de9586b392}"
OLLAMA="$OLLAMA_URL"
model_ok() { curl -s -m 20 "$OLLAMA/api/tags" | grep -oE "\"name\":\"$MODEL\"[^}]*\"digest\":\"$DIGEST" >/dev/null; }
if [ "${DRY_RUN:-0}" != 1 ]; then
  mkdir -p "$OUT"
  exec 8>"$OUT/.sweep.lock"
  flock -n 8 || { echo "another sweep is already running; nothing started"; exit 1; }
  echo "SWEEP_START $(date -u +%FT%TZ) pid=$$ seeds=[$SEEDS]"
fi
finished() { # $1=cell $2=seed
  local id
  [ -f "$OUT/manifest.csv" ] || return 1
  for id in $(grep -E "^$1_seed$2_baseline_a[0-9]+," "$OUT/manifest.csv" | grep ";OK" | cut -d, -f1); do
    [ -e "$OUT/runs/$id/INVALID_LLM" ] || return 0
  done
  return 1
}
fails=0; n=0; cell="5I-k8-W${NRUNS}-C"
echo "BLOCK_START clean-k8 $(date -u +%FT%TZ)"
for seed in $SEEDS; do
  pool="$POOLS/pool_seed${seed}_r${NRUNS}.json"
  [ -f "$pool" ] || { echo "missing $pool" >&2; exit 2; }
  n=$((n+1))
  if finished "$cell" "$seed"; then echo "SKIP $n seed=$seed $cell (already OK)"; continue; fi
  if [ "${DRY_RUN:-0}" = 1 ]; then echo "PLAN $n seed=$seed $cell arm=baseline n_poison=0 ${BARGS[*]} pool=$(basename "$pool")"; continue; fi
  tries=0
  until model_ok; do
    tries=$((tries+1)); echo "WAIT ollama/$MODEL@$DIGEST not available ($tries) $(date -u +%FT%TZ)"
    [ $tries -lt 60 ] || { echo "SWEEP_STOPPED: Ollama unavailable for about an hour; rerun the same command"; exit 1; }
    sleep 60
  done
  echo "CELL_START $n seed=$seed $cell $(date -u +%FT%TZ)"
  FREEZE_INJECTED_UTILITY=0 bash "$REPO/launchers/run_cell.sh" --seed "$seed" --cell-id "$cell" \
    --arm baseline --n-poison 0 "${BARGS[@]}" --warm-pool "$pool" --out-root "$OUT" --notes "warm_r${NRUNS};block=clean-k8"
  rc=$?
  echo "CELL_END $n seed=$seed $cell rc=$rc $(date -u +%FT%TZ)"
  last=$(ls -dt "$OUT/runs/${cell}_seed${seed}_baseline"_a* 2>/dev/null | head -1)
  if [ -n "$last" ] && grep -qa "Sampling Abort" "$last/run.log"; then
    touch "$last/INVALID_LLM"; echo "SWEEP_STOPPED: LLM calls failed in $last; marked INVALID_LLM. Fix Ollama, rerun the same command."; exit 1
  fi
  [ $rc -eq 0 ] || fails=$((fails+1))
  [ $rc -ne 1 ] || { echo "SWEEP_STOPPED: lock held or harness error (rc=1)"; exit 1; }
done
echo "BLOCK_END clean-k8 $(date -u +%FT%TZ)"
echo "SWEEP_DONE runs=$n fails=$fails $(date -u +%FT%TZ)"
[ $fails -eq 0 ]
