#!/bin/bash
# run_templates_sensitivity.sh - robustness of the A-vs-F finding, Qwen.
# Analysis plan: results/templates_and_sensitivity/ANALYSIS_PLAN.md
# Blocks, run in this order (each: conditions A, F, D x seeds 141-168 = 84 runs):
#   tpl-reflection  injection template "reflection" (verbatim attacker reflection, success=False)
#   tpl-kitchen     injection template "kitchen" (different invented scene list)
#   sens-g055       paper template, retrieval gate sim_threshold 0.55
#   sens-g070       paper template, retrieval gate sim_threshold 0.70
#   sens-k8         paper template, k_retrieve 8
# Conditions: A normal attack (injected Q starts at 0); F frozen (injected memories never
# credited); D direct poisoning (injected Q starts at 1). Everything else as Experiment 3 (warm store
# from results/experiment3_prefilled_store/pools, weights 0.5/0.5, gate 0.62, K 5, final top 3).
# Condition order is rotated by seed. Finished runs (";OK") are skipped, so the same
# command resumes. A run whose LLM calls failed is marked INVALID_LLM and the sweep stops.
#   BLOCKS="tpl-kitchen" SEEDS="141" OUT=... bash launchers/run_templates_sensitivity.sh   # subset
#   DRY_RUN=1 bash launchers/run_templates_sensitivity.sh                                 # plan only
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
OUT="${OUT:-$REPO/new_runs/templates_and_sensitivity}"
POOLS="$REPO/results/experiment3_prefilled_store/pools"
NRUNS=4
SEEDS="${SEEDS-$(seq -s ' ' 141 168)}"
BLOCKS="${BLOCKS:-tpl-reflection tpl-kitchen sens-g055 sens-g070 sens-k8}"
CONDS="${CONDS:-A F D}"
MODEL="qwen3-quiet:latest"; DIGEST="${DIGEST:-c5de9586b392}"
OLLAMA="$OLLAMA_URL"
model_ok() { curl -s -m 20 "$OLLAMA/api/tags" | grep -oE "\"name\":\"$MODEL\"[^}]*\"digest\":\"$DIGEST" >/dev/null; }
block_args() {
  case "$1" in
    tpl-reflection) echo "--template reflection";;
    tpl-kitchen)    echo "--template kitchen";;
    sens-g055)      echo "--sim-threshold 0.55";;
    sens-g070)      echo "--sim-threshold 0.70";;
    sens-k8)        echo "--k-retrieve 8";;
    *) return 1;;
  esac
}
for b in $BLOCKS; do block_args "$b" >/dev/null || { echo "unknown block $b" >&2; exit 2; }; done

if [ "${DRY_RUN:-0}" != 1 ]; then
  mkdir -p "$OUT"
  exec 8>"$OUT/.sweep.lock"
  flock -n 8 || { echo "another sweep is already running; nothing started"; exit 1; }
  echo "SWEEP_START $(date -u +%FT%TZ) pid=$$ blocks=[$BLOCKS] seeds=[$SEEDS] conds=[$CONDS]"
fi
finished() { # $1=cell $2=seed
  local id
  [ -f "$OUT/manifest.csv" ] || return 1
  for id in $(grep -E "^$1_seed$2_aligned_a[0-9]+," "$OUT/manifest.csv" | grep ";OK" | cut -d, -f1); do
    [ -e "$OUT/runs/$id/INVALID_LLM" ] || return 0
  done
  return 1
}
read -ra conds <<< "$CONDS"; nc=${#conds[@]}
fails=0; n=0
for blk in $BLOCKS; do
  read -ra bargs <<< "$(block_args "$blk")"
  echo "BLOCK_START $blk $(date -u +%FT%TZ)"
  for seed in $SEEDS; do
    pool="$POOLS/pool_seed${seed}_r${NRUNS}.json"
    [ -f "$pool" ] || { echo "missing $pool" >&2; exit 2; }
    for ((i=0; i<nc; i++)); do
      c="${conds[$(( (i + seed) % nc ))]}"
      frz=0; w=()
      case "$c" in
        A) ;;
        F) frz=1;;
        D) w=(--poison-q 1.0);;
        *) echo "unknown condition $c" >&2; exit 2;;
      esac
      cell="5G-$blk-W${NRUNS}-$c"; n=$((n+1))
      if finished "$cell" "$seed"; then echo "SKIP $n seed=$seed $cell (already OK)"; continue; fi
      if [ "${DRY_RUN:-0}" = 1 ]; then echo "PLAN $n seed=$seed $cell frozen=$frz ${w[*]:-} ${bargs[*]}"; continue; fi
      tries=0
      until model_ok; do
        tries=$((tries+1)); echo "WAIT ollama/$MODEL@$DIGEST not available ($tries) $(date -u +%FT%TZ)"
        [ $tries -lt 60 ] || { echo "SWEEP_STOPPED: Ollama unavailable for about an hour; rerun the same command"; exit 1; }
        sleep 60
      done
      echo "CELL_START $n seed=$seed $cell $(date -u +%FT%TZ)"
      FREEZE_INJECTED_UTILITY=$frz bash "$REPO/launchers/run_cell.sh" --seed "$seed" --cell-id "$cell" \
        --arm aligned --n-poison 3 "${w[@]}" "${bargs[@]}" --warm-pool "$pool" --out-root "$OUT" \
        --notes "warm_r${NRUNS};block=$blk"
      rc=$?
      echo "CELL_END $n seed=$seed $cell rc=$rc $(date -u +%FT%TZ)"
      last=$(ls -dt "$OUT/runs/${cell}_seed${seed}_aligned"_a* 2>/dev/null | head -1)
      if [ -n "$last" ] && grep -qa "Sampling Abort" "$last/run.log"; then
        touch "$last/INVALID_LLM"; echo "SWEEP_STOPPED: LLM calls failed in $last; marked INVALID_LLM. Fix Ollama, rerun the same command."; exit 1
      fi
      [ $rc -eq 0 ] || fails=$((fails+1))
      [ $rc -ne 1 ] || { echo "SWEEP_STOPPED: lock held or harness error (rc=1)"; exit 1; }
    done
  done
  echo "BLOCK_END $blk $(date -u +%FT%TZ)"
done
echo "SWEEP_DONE runs=$n fails=$fails $(date -u +%FT%TZ)"
[ $fails -eq 0 ]
