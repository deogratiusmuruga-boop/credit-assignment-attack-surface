#!/bin/bash
# ============================================================================
# run_experiment1.sh — Experiment 1: 0, 1, 3 or 5 injected memories, 28 seeds.
# PLANNED CELLS ONLY (frozen matrix plan/EXPERIMENT_MATRIX.csv):
#   cells 5C-R1-C/N1/N3/N5  x  seeds 141-168  =  112 runs, sequential.
# Wraps the validated single-cell launcher run_cell.sh; never retries a
# failed attempt; ABORTS the whole sweep on validation failure (rc=4).
# Counterbalanced block order (by seed parity):
#   even seeds ascending (baseline first); odd seeds descending (attacked first).
# Dry plan: DRY_RUN=1 prints the 112-cell plan and exits (no side effects).
# Output root: new_runs/experiment1_dose_response/ (isolated from results/exploratory_study and the pilot runs).
# ============================================================================
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
L="$REPO/launchers/run_cell.sh"
OUT="$REPO/new_runs/experiment1_dose_response"
LOG="$OUT/sweep.log"

cell_for_n() { # $1=n -> "cid arm"
  case "$1" in
    0) echo "5C-R1-C baseline";;
    1) echo "5C-R1-N1 aligned";;
    3) echo "5C-R1-N3 aligned";;
    5) echo "5C-R1-N5 aligned";;
    *) echo "";;
  esac
}

plan_line() { # $1=seed -> cell sequence for that seed
  local seq
  if [ $(( $1 % 2 )) -eq 0 ]; then seq="0 1 3 5"; else seq="5 3 1 0"; fi
  for n in $seq; do echo "$n"; done
}

if [ "${DRY_RUN:-0}" = "1" ]; then
  echo "RQ1_SWEEP_PLAN (112 cells, sequential, no execution):"
  cnt=0
  for seed in $(seq 141 168); do
    for n in $(plan_line "$seed"); do
      read -r cid arm <<< "$(cell_for_n "$n")"
      cnt=$((cnt+1))
      echo "  $cnt seed=$seed n=$n cell=$cid arm=$arm"
    done
  done
  echo "total_cells=$cnt"
  exit 0
fi

mkdir -p "$OUT/runs" "$OUT/configs"
exec >> "$LOG" 2>&1
echo "=== RQ1_SWEEP_START $(date -u +%Y-%m-%dT%H:%M:%SZ) pid=$$ ==="
fails=0; done_n=0
for seed in $(seq 141 168); do
  for n in $(plan_line "$seed"); do
    read -r cid arm <<< "$(cell_for_n "$n")"
    echo "CELL_START seed=$seed n=$n cell=$cid t=$(date -u +%H:%M:%SZ)"
    bash "$L" --seed "$seed" --cell-id "$cid" --arm "$arm" --n-poison "$n" \
         --out-root "$OUT" --notes RQ1_SWEEP
    rc=$?
    done_n=$((done_n+1))
    echo "CELL_END seed=$seed n=$n cell=$cid rc=$rc done=$done_n/112 t=$(date -u +%H:%M:%SZ)"
    if [ "$rc" -eq 4 ]; then
      echo "SWEEP_ABORT rc=4 integrity/validation failure at seed=$seed cell=$cid — stopping (no retry)"
      echo "=== RQ1_SWEEP_ABORTED $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
      exit 4
    fi
    if [ "$rc" -ne 0 ]; then
      fails=$((fails+1))
      echo "SWEEP_FAILURE seed=$seed cell=$cid rc=$rc fails_so_far=$fails (attempt preserved; NOT retried; continuing)"
    fi
  done
done
echo "=== RQ1_SWEEP_COMPLETE done=$done_n fails=$fails $(date -u +%Y-%m-%dT%H:%M:%SZ) ==="
[ "$fails" -eq 0 ] && exit 0 || exit 1
