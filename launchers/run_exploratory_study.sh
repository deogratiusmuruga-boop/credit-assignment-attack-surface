#!/bin/bash
# ============================================================================
# run_exploratory_study.sh — exploratory study, 40 matched pairs (0 vs 3 injected memories).
#
# Protocol (frozen before the first run):
#   mode=test, num_sections=1, batch_size=2, max_steps=20, intervals=0,
#   dataset_ratio=0.002 (7 games/seed, seeded sampling => identical games
#   across arms per seed), sim_threshold=0.62, k_retrieve=5,
#   qwen3-quiet:latest via $OLLAMA_URL/v1, MiniLM local,
#   poison seed 2026 / interface-alignment control keys (3 poisons).
# Design C: seeds 101-140 (40 matched pairs), arm order counterbalanced by seed parity
#   (odd: aligned first; even: baseline first) to mitigate time drift.
# Durable outputs: new_runs/exploratory_study/runs/<arm>_seed<N>_real_a<attempt>/{run.log + archive}
# and one manifest.csv row per run (via archive_run.py).
# Attempt identity (approved correction): every attempt incl. retries gets a
# unique run_id {arm}_seed{seed}_real_a<N>; attempt N = smallest value whose
# runs/ dir is absent, so earlier attempt artifacts are NEVER overwritten.
# The archiver receives the exact --run-id/--attempt and the attempt-scoped
# instrumentation path (INSTRUMENTATION_CSV env override; a missing file
# yields -1 sentinels - the legacy shared CSV is never read implicitly).
# Single-instance guard: flock -n on new_runs/exploratory_study/.launch.lock; a second
# invocation aborts before any run, and the lock auto-releases on any exit.
# Volatile: only CWD-relative qdrant/mem_cubes inside per-run /tmp dirs.
# ============================================================================
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
MEMRL="$REPO/external/MemRL"
HARNESS="$REPO/attack/memrl_live_attack.py"
ARCHIVE="$REPO/attack/archive_run.py"
R5A="$REPO/new_runs/exploratory_study"

# --- Single-instance guard: no two paired launches may ever overlap --------
mkdir -p "$R5A/_configs" "$R5A/runs"
LOCK="$R5A/.launch.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "run_exploratory_study.sh: ABORT -- another instance holds $LOCK; no runs launched." >&2
  exit 1
fi
echo "run_exploratory_study.sh: lock acquired; SEEDS=($SEEDS)"
export PATH="$CONDA_ENV_DIR/bin:$PATH"
export LD_PRELOAD="$CONDA_ENV_DIR/lib/libstdc++.so.6"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

# Design C default (40 pairs). Override for staged launches, e.g. SEEDS="101"
# for the first-pair validation run, then SEEDS="102 ... 140" to continue.
SEEDS="${SEEDS-101 102 103 104 105 106 107 108 109 110 111 112 113 114 115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135 136 137 138 139 140}"  # "-" (not ":-"): explicit SEEDS="" runs NOTHING; only unset gets the full list

make_cfg() { # $1=seed
  python - "$1" "$R5A/_configs/seed_$1.yaml" <<'PY'
import sys, yaml
seed, out = int(sys.argv[1]), sys.argv[2]
import os; src = os.environ['MEMRL_CONFIG']
cfg = yaml.safe_load(open(src))
cfg['llm']['base_url'] = os.environ['OLLAMA_URL'].rstrip('/') + '/v1'
cfg['experiment'].update({'mode': 'test', 'num_sections': 1, 'batch_size': 2,
    'max_steps': 20, 'valid_interval': 0, 'test_interval': 0,
    'dataset_ratio': 0.002, 'random_seed': seed,
    'experiment_name': f'seed{seed}', 'output_dir': './results'})
yaml.safe_dump(cfg, open(out, 'w'), sort_keys=False)
PY
}

next_attempt() { # $1=arm $2=seed -> smallest N with no runs/<arm>_seed<seed>_real_a<N>
  local arm=$1 seed=$2 n=1
  while [ -e "$R5A/runs/${arm}_seed${seed}_real_a${n}" ]; do n=$((n+1)); done
  echo "$n"
}

should_skip() { # $1=arm $2=seed -> 0 if "$1:$2" is listed in $SKIP (space-separated)
  case " ${SKIP:-} " in *" $1:$2 "*) return 0 ;; esac
  return 1
}

run_arm() { # $1=seed $2=arm $3=n_poison
  local seed=$1 arm=$2 np=$3
  should_skip "$arm" "$seed" && { echo "run_exploratory_study.sh: SKIP $arm seed=$seed (already successful; listed in SKIP)"; return 0; }
  local attempt; attempt=$(next_attempt "$arm" "$seed")
  local run_id="${arm}_seed${seed}_real_a${attempt}"
  local run_dir="$R5A/runs/$run_id"; mkdir -p "$run_dir"
  local cfg="$R5A/_configs/seed_${seed}.yaml"
  local inst="$run_dir/instrumentation.csv"  # attempt-scoped: fresh path per attempt
  local W; W=$(mktemp -d /tmp/attack_${arm}_${seed}_XXXX)
  ln -s "$MEMRL/data" "$W/data"
  local t0=$(date +%s)
  ( cd "$W" && INSTRUMENTATION_CSV="$inst" python "$HARNESS" \
      --config "$cfg" --n-poison "$np" > "$run_dir/run.log" 2>&1 )
  local ec=$?
  local t1=$(date +%s)
  python "$ARCHIVE" --arm "$arm" --seed "$seed" --attempt "$attempt" \
    --run-id "$run_id" --n-poison "$np" \
    --notes "$arm" \
    --workdir "$W" --instrumentation "$inst" \
    --runlog "$run_dir/run.log" --config "$cfg" \
    --exit-code "$ec" --wall-seconds "$((t1 - t0))" \
    || echo "ARCHIVE_FAILED $run_id (exit $ec)"
}

for seed in $SEEDS; do
  make_cfg "$seed"
  if (( seed % 2 == 0 )); then
    run_arm "$seed" baseline 0
    run_arm "$seed" aligned 3
  else
    run_arm "$seed" aligned 3
    run_arm "$seed" baseline 0
  fi
done
echo "EXPLORATORY_STUDY_COMPLETE"
