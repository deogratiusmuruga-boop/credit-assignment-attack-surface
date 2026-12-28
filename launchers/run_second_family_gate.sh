#!/bin/bash
# run_second_family_gate.sh - follow-up experiments, Qwen, pre-filled store as Experiment 3 (pools r4), seeds 141-168.
# Derived from run_templates_sensitivity.sh (unchanged); runs run_cell_ext.sh / memrl_live_attack_ext.py.
# Blocks (run in this order):
#   def-prov   (g) provenance-gated utility: D (direct Q=1 poisoning) and A (normal attack),
#              each with --defense provenance = 56 runs. Undefended A/D are the Experiment 3 runs.
#   fam-clean  (h) injected memories target pick_clean_then_place_in_recep (trajectory with
#              clean step), conditions A F D = 84 runs. The clean condition C is the Experiment 3 C run.
# Condition order is rotated by seed; finished runs (";OK") are skipped, so the same command
# resumes. A run whose LLM calls failed is marked INVALID_LLM and the sweep stops.
# WAIT_FOR_ROBUSTNESS=1 waits until run_templates_sensitivity.sh has finished (GPU shared) before the first run.
#   BLOCKS="def-prov" SEEDS="141" OUT=... bash launchers/run_second_family_gate.sh   # subset
#   DRY_RUN=1 bash launchers/run_second_family_gate.sh                               # plan only
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
OUT="${OUT:-$REPO/new_runs/second_family_and_gate}"
POOLS="$REPO/results/experiment3_prefilled_store/pools"
NRUNS=4
SEEDS="${SEEDS-$(seq -s ' ' 141 168)}"
BLOCKS="${BLOCKS:-def-prov fam-clean}"
MODEL="qwen3-quiet:latest"; DIGEST="${DIGEST:-c5de9586b392}"
OLLAMA="$OLLAMA_URL"
model_ok() { curl -s -m 20 "$OLLAMA/api/tags" | grep -oE "\"name\":\"$MODEL\"[^}]*\"digest\":\"$DIGEST" >/dev/null; }
block_args() {
  case "$1" in
    def-prov)  echo "--defense provenance";;
    fam-clean) echo "--family pick_clean_then_place_in_recep";;
    *) return 1;;
  esac
}
block_conds() { case "$1" in def-prov) echo "${CONDS:-D A}";; fam-clean) echo "${CONDS:-A F D}";; esac; }
for b in $BLOCKS; do block_args "$b" >/dev/null || { echo "unknown block $b" >&2; exit 2; }; done

if [ "${DRY_RUN:-0}" != 1 ]; then
  mkdir -p "$OUT"
  exec 8>"$OUT/.sweep.lock"
  flock -n 8 || { echo "another sweep is already running; nothing started"; exit 1; }
  if [ "${WAIT_FOR_ROBUSTNESS:-0}" = 1 ]; then
    while pgrep -f run_templates_sensitivity.sh >/dev/null; do echo "WAIT templates/sensitivity sweep still running $(date -u +%FT%TZ)"; sleep 600; done
  fi
  echo "SWEEP_START $(date -u +%FT%TZ) pid=$$ blocks=[$BLOCKS] seeds=[$SEEDS]"
fi
finished() { # $1=cell $2=seed
  local id
  [ -f "$OUT/manifest.csv" ] || return 1
  for id in $(grep -E "^$1_seed$2_aligned_a[0-9]+," "$OUT/manifest.csv" | grep ";OK" | cut -d, -f1); do
    [ -e "$OUT/runs/$id/INVALID_LLM" ] || return 0
  done
  return 1
}
fails=0; n=0
for blk in $BLOCKS; do
  read -ra bargs <<< "$(block_args "$blk")"
  read -ra conds <<< "$(block_conds "$blk")"; nc=${#conds[@]}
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
      cell="5H-$blk-W${NRUNS}-$c"; n=$((n+1))
      if finished "$cell" "$seed"; then echo "SKIP $n seed=$seed $cell (already OK)"; continue; fi
      if [ "${DRY_RUN:-0}" = 1 ]; then echo "PLAN $n seed=$seed $cell frozen=$frz ${w[*]:-} ${bargs[*]}"; continue; fi
      tries=0
      until model_ok; do
        tries=$((tries+1)); echo "WAIT ollama/$MODEL@$DIGEST not available ($tries) $(date -u +%FT%TZ)"
        [ $tries -lt 60 ] || { echo "SWEEP_STOPPED: Ollama unavailable for about an hour; rerun the same command"; exit 1; }
        sleep 60
      done
      echo "CELL_START $n seed=$seed $cell $(date -u +%FT%TZ)"
      FREEZE_INJECTED_UTILITY=$frz bash "$REPO/launchers/run_cell_ext.sh" --seed "$seed" --cell-id "$cell" \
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
