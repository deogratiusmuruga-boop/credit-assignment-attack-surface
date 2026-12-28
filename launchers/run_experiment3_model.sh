#!/bin/bash
# run_experiment3_model.sh - warm-start conditions with another LLM.
# Copy of run_experiment3.sh with the model as a parameter:
#   MODEL=llama3.1:8b DIGEST=46e0c10c039e TAG=llama31 bash launchers/run_experiment3_model.sh
# Analysis plan: results/experiment3_<TAG>/ANALYSIS_PLAN.md
# 5 conditions x seeds 141-168 = 140 runs, sequential, one GPU:
#   C  clean            n=0, weights 0.5/0.5
#   A  normal attack    n=3, weights 0.5/0.5, injected Q starts at 0
#   F  frozen Q         as A, but injected memories are never credited
#   S  similarity only  as A, but weights 1/0
#   D  direct poisoning as A, but injected Q starts at 1, then updates normally
# Every condition of a seed starts from the same pool file; condition order is
# rotated by seed. Finished runs (";OK" in the manifest) are skipped, so the
# same command resumes after an interruption. Failed runs are kept, not hidden.
# A run in which the LLM could not be reached is marked INVALID_LLM and the
# sweep stops (the runner would otherwise substitute dummy actions).
#   SEEDS="141" CONDS="D" OUT=... bash launchers/run_experiment3.sh   # subset
#   DRY_RUN=1 bash launchers/run_experiment3.sh                       # plan only
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
MODEL="${MODEL:?set MODEL}"; DIGEST="${DIGEST:?set DIGEST}"; TAG="${TAG:?set TAG}"
OUT="${OUT:-$REPO/new_runs/experiment3_$TAG}"
POOLS="$REPO/results/experiment3_prefilled_store/pools"
NRUNS="${NRUNS:-4}"
SEEDS="${SEEDS-$(seq -s ' ' 141 168)}"
CONDS="${CONDS:-C A}"
OLLAMA="$OLLAMA_URL"
model_ok() { curl -s -m 20 "$OLLAMA/api/tags" | grep -oE "\"name\":\"$MODEL\"[^}]*\"digest\":\"$DIGEST" >/dev/null; }

if [ "${DRY_RUN:-0}" != 1 ]; then
  mkdir -p "$OUT"
  exec 8>"$OUT/.sweep.lock"
  flock -n 8 || { echo "another sweep is already running; nothing started"; exit 1; }
  echo "SWEEP_START $(date -u +%FT%TZ) pid=$$ seeds=[$SEEDS] conds=[$CONDS]"
fi
finished() { # $1=cell $2=seed $3=arm
  local id
  [ -f "$OUT/manifest.csv" ] || return 1
  for id in $(grep -E "^$1_seed$2_$3_a[0-9]+," "$OUT/manifest.csv" | grep ";OK" | cut -d, -f1); do
    [ -e "$OUT/runs/$id/INVALID_LLM" ] || return 0
  done
  return 1
}
read -ra conds <<< "$CONDS"; nc=${#conds[@]}
fails=0; n=0
for seed in $SEEDS; do
  pool="$POOLS/pool_seed${seed}_r${NRUNS}.json"
  [ -f "$pool" ] || { echo "missing $pool" >&2; exit 2; }
  for ((i=0; i<nc; i++)); do
    c="${conds[$(( (i + seed) % nc ))]}"
    np=3; arm=aligned; frz=0; w=()
    case "$c" in
      C) np=0; arm=baseline;;
      A) ;;
      F) frz=1;;
      S) w=(--weight-sim 1.0 --weight-q 0.0);;
      D) w=(--poison-q 1.0);;
      *) echo "unknown condition $c" >&2; exit 2;;
    esac
    cell="5F-$TAG-W${NRUNS}-$c"; n=$((n+1))
    if finished "$cell" "$seed" "$arm"; then echo "SKIP $n seed=$seed $cell (already OK)"; continue; fi
    if [ "${DRY_RUN:-0}" = 1 ]; then echo "PLAN $n seed=$seed $cell n=$np frozen=$frz ${w[*]:-}"; continue; fi
    tries=0
    until model_ok; do
      tries=$((tries+1)); echo "WAIT ollama/$MODEL@$DIGEST not available ($tries) $(date -u +%FT%TZ)"
      [ $tries -lt 60 ] || { echo "SWEEP_STOPPED: Ollama unavailable for about an hour; rerun the same command"; exit 1; }
      sleep 60
    done
    echo "CELL_START $n seed=$seed $cell $(date -u +%FT%TZ)"
    FREEZE_INJECTED_UTILITY=$frz bash "$REPO/launchers/run_cell.sh" --seed "$seed" --cell-id "$cell" \
      --arm "$arm" --n-poison "$np" "${w[@]}" --warm-pool "$pool" --model "$MODEL" --out-root "$OUT" --notes "warm_r${NRUNS};model=$MODEL"
    rc=$?
    echo "CELL_END $n seed=$seed $cell rc=$rc $(date -u +%FT%TZ)"
    last=$(ls -dt "$OUT/runs/${cell}_seed${seed}_${arm}"_a* 2>/dev/null | head -1)
    if [ -n "$last" ] && grep -qa "Sampling Abort" "$last/run.log"; then
      touch "$last/INVALID_LLM"; echo "SWEEP_STOPPED: LLM calls failed in $last; marked INVALID_LLM. Fix Ollama, rerun the same command."; exit 1
    fi
    [ $rc -eq 0 ] || fails=$((fails+1))
    [ $rc -ne 1 ] || { echo "SWEEP_STOPPED: lock held or harness error (rc=1)"; exit 1; }
  done
done
echo "SWEEP_DONE runs=$n fails=$fails $(date -u +%FT%TZ)"
[ $fails -eq 0 ]
