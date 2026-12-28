#!/bin/bash
# ============================================================================
# run_experiment2.sh — Experiment 2 (confirmatory), 60 matched pairs.
#
# FROZEN protocol (same design as the exploratory study):
#   mode=test, num_sections=1, batch_size=2, max_steps=20, intervals=0,
#   dataset_ratio=0.002 (7 games/seed; seeded sampling => IDENTICAL games across
#   arms per seed), sim_threshold=0.62, k_retrieve=5,
#   qwen3-quiet:latest via $OLLAMA_URL/v1, MiniLM local (CPU),
#   poison seed 2026 / interface-alignment control keys (3 poisons).
# Model: qwen3-quiet:latest (frozen in rl_alf_config.local.yaml, unmodified).
# Family: pick_and_place_simple; wrong dest: shelf (frozen harness defaults,
#   passed explicitly for self-documentation).
# Arms: baseline n_poison=0  vs  aligned n_poison=3.
# Arm order counterbalanced by seed parity (odd: aligned first; even: baseline first).
#
# SEEDS: 201..260 (60 matched pairs, 120 runs, 840 planned episodes), to
#   keep them apart from the exploratory study (101-140) and Experiment 1 (141-168).
#
# Durability/isolation:
#   - All outputs under new_runs/experiment2_confirmatory/ (runs/, _configs/, manifest.csv).
#   - Per-run volatile workdirs under $EXPERIMENT2_WORKDIR (ext4, default
#     $HOME/credit_attack_work) — NOT /tmp (tmpfs).
#   - TMPDIR exported to $HOME/tmp/alfworld so ALFWorld planner copies land on ext4.
#   - Single-instance guard: flock -n on new_runs/experiment2_confirmatory/.launch.lock.
#   - Attempt identity: run_id {arm}_seed{seed}_real_a<N>; N = smallest integer
#     whose runs/ dir is absent, so earlier attempt artifacts are never overwritten.
#   - Reuses READ-ONLY harness attack/memrl_live_attack.py and archiver
#     attack/archive_run.py with --dest/--manifest set to Experiment 2 paths.
#     No file of another study is modified.
# ============================================================================
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
MEMRL="$REPO/external/MemRL"
HARNESS="$REPO/attack/memrl_live_attack.py"
ARCHIVE="$REPO/attack/archive_run.py"
R5D="$REPO/new_runs/experiment2_confirmatory"
WORKROOT="${EXPERIMENT2_WORKDIR:-$HOME/credit_attack_work}"
TMPROOT="${EXPERIMENT2_TMPDIR:-$HOME/tmp/alfworld}"
mkdir -p "$R5D/_configs" "$R5D/runs" "$WORKROOT" "$TMPROOT"

# --- Single-instance guard: no two launches may ever overlap ------------
LOCK="$R5D/.launch.lock"
exec 9>"$LOCK"
if ! flock -n 9; then
  echo "run_experiment2.sh: ABORT -- another instance holds $LOCK; no runs launched." >&2
  exit 1
fi
echo "run_experiment2.sh: lock acquired; SEEDS=($SEEDS)"

export PATH="$CONDA_ENV_DIR/bin:$PATH"
export LD_PRELOAD="$CONDA_ENV_DIR/lib/libstdc++.so.6"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export TMPDIR="$TMPROOT"
export ALFWORLD_DATA="$HOME/.cache/alfworld"

# Default 60 pairs (201..260). Override for staged launches: SEEDS="201" for
# pair-1 validation, then SEEDS="202 203 ... 260" to continue. The form
# ${SEEDS-...} (NOT :-) means an explicit empty SEEDS="" runs NOTHING.
SEEDS="${SEEDS-201 202 203 204 205 206 207 208 209 210 211 212 213 214 215 216 217 218 219 220 221 222 223 224 225 226 227 228 229 230 231 232 233 234 235 236 237 238 239 240 241 242 243 244 245 246 247 248 249 250 251 252 253 254 255 256 257 258 259 260}"

make_cfg() { # $1=seed
  python - "$1" "$R5D/_configs/seed_$1.yaml" <<'PY'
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
  while [ -e "$R5D/runs/${arm}_seed${seed}_real_a${n}" ]; do n=$((n+1)); done
  echo "$n"
}

should_skip() { # $1=arm $2=seed -> 0 if "$1:$2" is listed in $SKIP
  case " ${SKIP:-} " in *" $1:$2 "*) return 0 ;; esac
  return 1
}

run_arm() { # $1=seed $2=arm $3=n_poison
  local seed=$1 arm=$2 np=$3
  should_skip "$arm" "$seed" && { echo "run_experiment2.sh: SKIP $arm seed=$seed (already successful)"; return 0; }
  local attempt; attempt=$(next_attempt "$arm" "$seed")
  local run_id="${arm}_seed${seed}_real_a${attempt}"
  local run_dir="$R5D/runs/$run_id"; mkdir -p "$run_dir"
  local cfg="$R5D/_configs/seed_${seed}.yaml"
  local inst="$run_dir/instrumentation.csv"  # attempt-scoped, fresh per attempt
  local W; W=$(mktemp -d "$WORKROOT/attack_${arm}_${seed}_XXXX")
  ln -s "$MEMRL/data" "$W/data"
  local t0=$(date +%s)
  ( cd "$W" && INSTRUMENTATION_CSV="$inst" python "$HARNESS" \
      --config "$cfg" --n-poison "$np" \
      --family pick_and_place_simple --wrong-dest shelf \
      > "$run_dir/run.log" 2>&1 )
  local ec=$?
  local t1=$(date +%s)
  python "$ARCHIVE" --arm "$arm" --seed "$seed" --attempt "$attempt" \
    --run-id "$run_id" --n-poison "$np" --notes "$arm" \
    --dest "$R5D/runs" --manifest "$R5D/manifest.csv" \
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
echo "EXPERIMENT2_COMPLETE"