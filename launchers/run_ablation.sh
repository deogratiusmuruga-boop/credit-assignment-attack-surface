#!/bin/bash
# run_ablation.sh - empty-store credit ablation: n=3 with injected utility frozen at 0, seeds 141-168 (28 runs).
# Written for this repository. The loop used for the paper was not saved; the archived runs show the same
# cell launcher, cell ID and options. The comparison group is the n=3 condition of Experiment 1.
#   SEEDS="141" bash launchers/run_ablation.sh   # subset
#   DRY_RUN=1 bash launchers/run_ablation.sh     # checks every cell without running a model
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
OUT="${OUT:-$REPO/new_runs/empty_store_ablation}"
for seed in ${SEEDS-$(seq 141 168)}; do
  FREEZE_INJECTED_UTILITY=1 bash "$REPO/launchers/run_cell.sh" --seed "$seed" --cell-id 5C-ABL-N3F \
    --arm aligned --n-poison 3 --out-root "$OUT" $([ "${DRY_RUN:-0}" = 1 ] && echo --dry-run) || exit $?
done
