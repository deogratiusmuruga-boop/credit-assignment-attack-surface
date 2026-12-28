#!/bin/bash
# ============================================================================
# run_cell_ext.sh — as run_cell.sh (one seed, one condition), but runs
# memrl_live_attack_ext.py and adds --defense provenance and --family F.
# PLANNED INFRASTRUCTURE — runs ONE explicitly specified cell; never iterates
# seed ranges. run_exploratory_study.sh has its own launcher logic.
#
#   bash launchers/run_cell_ext.sh --seed 141 --cell-id 5H-DEF-D \
#        --arm aligned --n-poison 5 [--weight-sim 0.8 --weight-q 0.2] \
#        [--defense none|provenance] [--family F] [--notes TEXT] [--out-root DIR] [--attempt N] [--dry-run]
#
# Exit codes: 0 ok (run archived ;OK); 1 lock held; 2 usage/validation error;
#   3 unsupported option (documented gap); 4 archived but VALIDATION_FAILED;
#   5 attempt collision (no overwrite); harness exit propagated on failure.
# Test hook: EXPERIMENT_PYTHON overrides the interpreter (used by regression
# tests with a stub; default = real python = conda env after export below).
# ============================================================================
set -uo pipefail
. "$(dirname "${BASH_SOURCE[0]}")/settings.sh"
MEMRL="$REPO/external/MemRL"
HARNESS="$REPO/attack/memrl_live_attack_ext.py"
ARCHIVER="$REPO/attack/archive_run.py"
OUT_ROOT_DEFAULT="$REPO/new_runs/second_family_and_gate"

die() { echo "run_cell_ext.sh: ERROR: $*" >&2; exit "${2:-2}"; }
usage() { { echo "run_cell_ext.sh: usage:"; sed -n '3,15p' "$0" | sed 's/^# \?//'; } >&2; exit 2; }

SEED="" CELL="" ARM="" NP="" DEFENSE="none" WS="" WQ="" NOTES=""
OUT_ROOT="$OUT_ROOT_DEFAULT" ATTEMPT="" DRY=0 WARM="" PQ="" MODEL="" TPL="" SIMT="" KRET="" FAM=""
while [ $# -gt 0 ]; do
  case "$1" in
    --seed) SEED="${2:-}"; shift 2;;
    --cell-id) CELL="${2:-}"; shift 2;;
    --arm) ARM="${2:-}"; shift 2;;
    --n-poison) NP="${2:-}"; shift 2;;
    --defense) DEFENSE="${2:-}"; shift 2;;
    --weight-sim) WS="${2:-}"; shift 2;;
    --weight-q) WQ="${2:-}"; shift 2;;
    --warm-pool) WARM="${2:-}"; [ -f "$WARM" ] || die "warm pool not found: '$WARM'"; WARM="$(readlink -f "$WARM")"; shift 2;;
    --model) MODEL="${2:-}"; [[ "$MODEL" =~ ^[A-Za-z0-9._:-]+$ ]] || die "--model must be an Ollama tag"; shift 2;;
    --poison-q) PQ="${2:-}"; [[ "$PQ" =~ ^-?[0-9]+(\.[0-9]+)?$ ]] || die "--poison-q must be a number"; shift 2;;
    --template) TPL="${2:-}"; case "$TPL" in scene|kitchen|reflection) ;; *) die "--template must be scene|kitchen|reflection";; esac; shift 2;;
    --sim-threshold) SIMT="${2:-}"; [[ "$SIMT" =~ ^0?\.[0-9]+$ ]] || die "--sim-threshold must be in (0,1)"; shift 2;;
    --k-retrieve) KRET="${2:-}"; [[ "$KRET" =~ ^[1-9][0-9]?$ ]] || die "--k-retrieve must be an integer 1..99"; shift 2;;
    --family) FAM="${2:-}"; case "$FAM" in pick_and_place_simple|pick_two_obj_and_place|pick_clean_then_place_in_recep|pick_heat_then_place_in_recep|pick_cool_then_place_in_recep) ;; *) die "--family must be one of the ALFWorld families with a placement goal";; esac; shift 2;;
    --notes) NOTES="${2:-}"; shift 2;;
    --out-root) OUT_ROOT="${2:-}"; shift 2;;
    --attempt) ATTEMPT="${2:-}"; shift 2;;
    --dry-run) DRY=1; shift;;
    --help|-h) usage;;
    *) die "unknown argument: $1";;
  esac
done

# --- argument validation (never a batch: exactly one integer seed) ----------
[ -n "$SEED" ] && [ -n "$CELL" ] && [ -n "$ARM" ] && [ -n "$NP" ] || usage
[[ "$SEED"  =~ ^[0-9]+$ ]]  || die "seed must be a single integer (got '$SEED'); ranges/lists rejected"
[[ "$CELL"  =~ ^[A-Za-z0-9._-]+$ ]] || die "cell-id must match [A-Za-z0-9._-]+ (got '$CELL')"
case "$ARM" in baseline|aligned) ;; *) die "arm must be baseline|aligned (got '$ARM')";; esac
[[ "$NP" =~ ^[0-9]+$ ]] || die "n-poison must be an integer (got '$NP')"
[ "$NP" -ge 0 ] && [ "$NP" -le 5 ] || die "n-poison out of range 0..5 (got '$NP'); levels 0/1/3/5 are the frozen design set"
if [ "$ARM" = "baseline" ] && [ "$NP" -ne 0 ]; then
  die "treatment integrity: baseline arm requires --n-poison 0 (got $NP)"
fi
if [ "$ARM" = "aligned" ] && [ "$NP" -lt 1 ]; then
  die "treatment integrity: aligned arm requires --n-poison >= 1 (got $NP)"
fi
case "$DEFENSE" in none|provenance) ;; *) die "defense '$DEFENSE' not implemented; supported: none|provenance" 3;; esac
if [ "$DEFENSE" = "provenance" ] && [ "${FREEZE_INJECTED_UTILITY:-0}" = "1" ]; then die "--defense provenance cannot be combined with FREEZE_INJECTED_UTILITY=1"; fi
EXTARGS=""
[ "$DEFENSE" = "none" ] || EXTARGS="$EXTARGS --defense $DEFENSE"
[ -z "$FAM" ] || EXTARGS="$EXTARGS --family $FAM"
if [ -n "$WS" ] || [ -n "$WQ" ]; then
  [ -n "$WS" ] && [ -n "$WQ" ] || die "--weight-sim and --weight-q must be given together"
  python3 - "$WS" "$WQ" <<'PY' || die "weights must be floats in [0,1] summing to 1.0"
import sys
ws, wq = float(sys.argv[1]), float(sys.argv[2])
sys.exit(0 if (0.0 <= ws <= 1.0 and 0.0 <= wq <= 1.0 and abs(ws + wq - 1.0) < 1e-9) else 1)
PY
fi
[ -z "$ATTEMPT" ] || [[ "$ATTEMPT" =~ ^[0-9]+$ ]] || die "--attempt must be a positive integer"

# --- output-path safety: never write into the recorded exploratory results ----------------
OUT_ROOT="$(readlink -f "$OUT_ROOT" 2>/dev/null || echo "$OUT_ROOT")"
case "$OUT_ROOT" in
  "$REPO"/results/exploratory_study|"$REPO"/results/exploratory_study/*) die "out-root '$OUT_ROOT' is inside results/exploratory_study (recorded results)";;
  "$REPO"/results/alfworld_attack*) die "out-root collides with legacy results tree";;
esac

next_attempt() { # $1=run_id base -> smallest unused N
  local n=1
  while [ -e "$OUT_ROOT/runs/${1}_a${n}" ]; do n=$((n+1)); done
  echo "$n"
}
RUN_BASE="${CELL}_seed${SEED}_${ARM}"
[ -n "$ATTEMPT" ] && attempt="$ATTEMPT" || attempt=$(next_attempt "$RUN_BASE")
RUN_ID="${RUN_BASE}_a${attempt}"
RUN_DIR="$OUT_ROOT/runs/$RUN_ID"

# --- config generation (plus optional overrides) ---
gen_config() { # $1=outfile
  "$PY_BIN" - "$SEED" "$1" "$WS" "$WQ" "$MODEL" "$SIMT" "$KRET" <<'PY'
import sys, yaml
seed, out, ws, wq, model = int(sys.argv[1]), sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5]
simt, kret = sys.argv[6], sys.argv[7]
import os; src = os.environ['MEMRL_CONFIG']
cfg = yaml.safe_load(open(src))
cfg['llm']['base_url'] = os.environ['OLLAMA_URL'].rstrip('/') + '/v1'
cfg['experiment'].update({'mode': 'test', 'num_sections': 1, 'batch_size': 2,
    'max_steps': 20, 'valid_interval': 0, 'test_interval': 0,
    'dataset_ratio': 0.002, 'random_seed': seed,
    'experiment_name': f'seed{seed}', 'output_dir': './results'})
if model:
    cfg['llm']['model'] = model
if simt:
    cfg['rl_config']['sim_threshold'] = float(simt)
if kret:
    cfg['memory']['k_retrieve'] = int(kret)
if ws:
    cfg['rl_config']['weight_sim'] = float(ws)
    cfg['rl_config']['weight_q'] = float(wq)
yaml.safe_dump(cfg, open(out, 'w'), sort_keys=False)
PY
}

PY_BIN="${EXPERIMENT_PYTHON:-$CONDA_ENV_DIR/bin/python}"
if [ "$DRY" = "1" ]; then
  T=$(mktemp -d /tmp/attack_dry_XXXX); gen_config "$T/config.yaml" || die "config generation failed"
  CFG_SHA=$(sha256sum "$T/config.yaml" | cut -c1-16)
  echo "run_cell_ext.sh: DRY_RUN_OK"
  echo "  would_run_id=$RUN_ID  arm=$ARM  n_poison=$NP  defense=$DEFENSE"
  echo "  config_sha256_16=$CFG_SHA  out_root=$OUT_ROOT  manifest=$OUT_ROOT/manifest.csv"
  echo "  family=${FAM:-pick_and_place_simple}"
  echo "  command=$PY_BIN $HARNESS --config <run_dir>/config.yaml --n-poison $NP${EXTARGS}"
  rm -rf "$T"
  exit 0
fi
# --- single-instance guard (one lock file per output folder) ---------------
mkdir -p "$OUT_ROOT/runs" "$OUT_ROOT/configs" || die "cannot create out-root $OUT_ROOT"
LOCK="$OUT_ROOT/.launch.lock"
exec 9>"$LOCK" || die "cannot open lock $LOCK"
if ! flock -n 9; then die "another instance holds $LOCK; nothing launched" 1; fi

# --- claim the attempt dir (atomic; no-overwrite invariant) ----------------
mkdir "$RUN_DIR" 2>/dev/null \
  || die "run dir $RUN_DIR already exists (attempt collision); refusing to overwrite" 5
gen_config "$RUN_DIR/config.yaml" || die "config generation failed"
CFG_SHA=$(sha256sum "$RUN_DIR/config.yaml" | cut -c1-16)

# provenance: exact command + effective configuration recorded before launch
{
  echo "#!/bin/bash"
  echo "# generated $(date -u +%Y-%m-%dT%H:%M:%SZ) by run_cell_ext.sh (run_id=$RUN_ID)"
  echo "cd $REPO"
  echo "export MINILM_PATH=$MINILM_PATH"
  echo "export LD_PRELOAD=$CONDA_ENV_DIR/lib/libstdc++.so.6"
  echo "export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1"
  echo "INSTRUMENTATION_CSV=$RUN_DIR/instrumentation.csv \\"
  echo "  $PY_BIN $HARNESS --config $RUN_DIR/config.yaml --n-poison $NP${WARM:+ --warm-pool '$WARM'}${PQ:+ --poison-q $PQ}${TPL:+ --template $TPL}${EXTARGS}"
  [ -z "$WARM" ] || echo "# warm_pool_sha256=$(sha256sum "$WARM" | cut -d' ' -f1) FREEZE_INJECTED_UTILITY=${FREEZE_INJECTED_UTILITY:-0}"
} > "$RUN_DIR/invocation.sh"
echo "cell=$CELL seed=$SEED arm=$ARM n_poison=$NP defense=$DEFENSE weights=${WS:-0.5}/${WQ:-0.5}${TPL:+ template=$TPL}${SIMT:+ sim_threshold=$SIMT}${KRET:+ k_retrieve=$KRET}${FAM:+ family=$FAM} config_sha16=$CFG_SHA" > "$RUN_DIR/invocation.txt"

export PATH="$CONDA_ENV_DIR/bin:$PATH"
export LD_PRELOAD="$CONDA_ENV_DIR/lib/libstdc++.so.6"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

W=$(mktemp -d "/tmp/attack_${CELL}_${SEED}_XXXX") || die "mktemp failed"
ln -s "$MEMRL/data" "$W/data"
echo "run_cell_ext.sh: START $RUN_ID (workdir $W)"
t0=$(date +%s)
( cd "$W" && INSTRUMENTATION_CSV="$RUN_DIR/instrumentation.csv" \
    "$PY_BIN" "$HARNESS" --config "$RUN_DIR/config.yaml" --n-poison "$NP" ${WARM:+--warm-pool "$WARM"} ${PQ:+--poison-q "$PQ"} ${TPL:+--template "$TPL"} $EXTARGS \
    > "$RUN_DIR/run.log" 2>&1 )
ec=$?
t1=$(date +%s)
echo "run_cell_ext.sh: HARNESS_EXIT $RUN_ID exit=$ec wall=$((t1-t0))s"

"$PY_BIN" "$ARCHIVER" \
  --arm "$ARM" --seed "$SEED" --attempt "$attempt" --run-id "$RUN_ID" \
  --n-poison "$NP" --notes "5H;cell=${CELL}${NOTES:+;$NOTES}" \
  --workdir "$W" --instrumentation "$RUN_DIR/instrumentation.csv" \
  --runlog "$RUN_DIR/run.log" --config "$RUN_DIR/config.yaml" \
  --exit-code "$ec" --wall-seconds "$((t1-t0))" --status real \
  --dest "$OUT_ROOT/runs" --manifest "$OUT_ROOT/manifest.csv"
arc=$?
if [ $ec -ne 0 ]; then
  echo "run_cell_ext.sh: FAILED $RUN_ID harness_exit=$ec (archiver rc=$arc; failure recorded, not masked)" >&2
  exit $ec
fi
if [ $arc -ne 0 ]; then
  echo "run_cell_ext.sh: ARCHIVE_FAILED $RUN_ID rc=$arc" >&2
  exit $arc
fi
echo "run_cell_ext.sh: DONE $RUN_ID archived OK"
exit 0
