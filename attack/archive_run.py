"""
archive_run.py — archive one run's artifacts into results/exploratory_study/ and
append a manifest row. Used by run_exploratory_study.sh AFTER each run completes.

- Durable destination: results/exploratory_study/runs/<run_id>/ (never /tmp)
- Summaries (episodes/wins/exposure/credits) are derived from the archived
  files themselves, never asserted.
- --dry-run validates all logic against a fixture without touching the real
  manifest (writes manifest_dryrun.csv instead).
- Attempt identity (Design C correction): the launcher passes an explicit
  unique --run-id and --attempt for every attempt incl. retries. Dest dir is
  created up front and CANNOT overwrite a previous attempt's artifacts
  (guarded: instrumentation/config/cum_state clash -> abort, rc 5).
- Stale-CSV protection: --instrumentation must point at this attempt's
  attempt-scoped file; a missing file records -1 sentinels (legacy
  results/memrl_live_attack_log.csv is never read implicitly).
- credit_verify.match is validated NUMERIC-SAFE ("1", "1.0", 1 all pass);
  mismatches append ;CREDIT_VERIFY_MISMATCH=n and fail validation.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RESULTS_5A = REPO / "new_runs/exploratory_study"
MANIFEST_COLS = ["run_id", "arm", "seed", "attempt", "n_poison", "status", "logged_at_utc",
                 "wall_seconds", "exit_code", "episodes", "wins",
                 "poison_exposed_episodes", "poison_credit_steps", "inject_count",
                 "instrumentation_rows", "config_sha256", "artifact_dir", "notes"]

SNAP_GLOBS = [
    "results/alfworld_attack/snapshot/1/local_cache/cum_state.json",
    "results/alfworld_attack/snapshot/1/local_cache/q_cache.json",
    "results/alfworld_attack/snapshot/1/local_cache/dict_memory.json",
    "results/alfworld_attack/snapshot/1/local_cache/query_embeddings.json",
    "results/alfworld_attack/snapshot/1/cube/textual_memory.json",
    "results/alfworld_attack/local_cache/cum_state.json",
]


def summarize_instrumentation(path: Path) -> dict:
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    def n(event): return sum(1 for r in rows if r.get("event") == event)
    exposed = sum(1 for r in rows if r.get("event") == "retrieve"
                  and float(r.get("poisoned_retrieved") or 0) > 0)
    def match_ok(r):
        # Numeric-safe: CSV writers serialize 1 as "1" or "1.0".
        try:
            return abs(float(r.get("match")) - 1.0) < 1e-9
        except (TypeError, ValueError):
            return False
    ver = [r for r in rows if r.get("event") == "credit_verify"]
    return {
        "episodes": n("retrieve"),
        "poison_exposed_episodes": exposed,
        "poison_credit_steps": n("credit_step"),
        "inject_count": n("inject"),
        "instrumentation_rows": len(rows),
        "credit_verify_rows": len(ver),
        "credit_verify_mismatch": sum(1 for r in ver if not match_ok(r)),
    }


def summarize_wins(workdir: Path) -> tuple[int, Path | None]:
    for rel in SNAP_GLOBS:
        p = workdir / rel
        if p.is_file():
            try:
                cs = json.load(open(p, encoding="utf-8"))
                return len(cs.get("success_ids", [])), p
            except Exception:
                continue
    return -1, None  # missing cum_state -> sentinel, must fail validation


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=["aligned", "baseline"])
    ap.add_argument("--seed", required=True, type=int)
    ap.add_argument("--n-poison", required=True, type=int)
    ap.add_argument("--workdir", required=True)
    ap.add_argument("--instrumentation", required=True)
    ap.add_argument("--runlog", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--exit-code", required=True, type=int)
    ap.add_argument("--wall-seconds", required=True, type=float)
    ap.add_argument("--status", default="real", help="real|pilot|dry_run")
    ap.add_argument("--notes", default="")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--dest", default=str(RESULTS_5A / "runs"))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--run-id", default=None,
                    help="explicit attempt-unique archive id from the launcher; "
                         "default derives arm/seed/status (legacy, discouraged)")
    ap.add_argument("--attempt", default="",
                    help="attempt number for this (arm, seed); stored in manifest")
    args = ap.parse_args()

    run_id = args.run_id or f"{args.arm}_seed{args.seed}_{args.status}"
    manifest = Path(args.manifest) if args.manifest else (
        RESULTS_5A / ("manifest_dryrun.csv" if args.dry_run else "manifest.csv"))
    dest = Path(args.dest) / run_id
    dest.mkdir(parents=True, exist_ok=True)

    inst, log, cfg, work = Path(args.instrumentation), Path(args.runlog), Path(args.config), Path(args.workdir)

    def safe_copy(src: Path, name: str) -> None:
        tgt = dest / name
        try:
            if src.is_file() and src.resolve() != tgt.resolve():
                shutil.copy2(src, tgt)
        except OSError:
            pass

    # Never overwrite a previous attempt: refuse when the run_id dir already
    # holds artifacts that are NOT this attempt's own inputs. run.log (from
    # the launcher) and the attempt-scoped instrumentation may pre-exist;
    # anything else means an earlier archive of this run_id.
    clash = []
    for name, src in (("instrumentation.csv", inst), ("config.yaml", cfg),
                      (cfg.name, cfg), ("cum_state.json", None)):
        p2 = dest / name
        if p2.is_file() and (src is None or p2.resolve() != src.resolve()):
            clash.append(name)
    if clash:
        print(f"ABORT: run_id={run_id} already archived in {dest} ({clash}); "
              "refusing to overwrite previous attempt artifacts", file=sys.stderr)
        return 5

    def artifact_dir_str() -> str:
        if args.dry_run:
            return str(dest)
        try:
            return str(dest.relative_to(REPO))
        except ValueError:  # custom --dest outside the repo (tests/manual)
            return str(dest)

    def append_row(row: dict) -> None:
        write_header = not manifest.exists()
        with open(manifest, "a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=MANIFEST_COLS)
            if write_header:
                w.writeheader()
            w.writerow(row)

    def failed_row(notes: str) -> dict:
        """Durable row when required artifacts are missing. Count fields use
        -1 = unavailable (never silently zero / never marked successful)."""
        sha = "UNKNOWN"
        if cfg.is_file():
            sha = hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]
        art = artifact_dir_str()
        return {
            "run_id": run_id, "arm": args.arm, "seed": args.seed,
            "attempt": args.attempt,
            "n_poison": args.n_poison, "status": args.status,
            "logged_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "wall_seconds": round(args.wall_seconds, 1),
            "exit_code": args.exit_code,
            "episodes": -1, "wins": -1, "poison_exposed_episodes": -1,
            "poison_credit_steps": -1, "inject_count": -1,
            "instrumentation_rows": -1, "config_sha256": sha,
            "artifact_dir": art, "notes": notes + ";VALIDATION_FAILED",
        }

    missing = [str(p) for p in (inst, log, cfg) if not p.is_file()]
    if missing:
        safe_copy(inst, "instrumentation.csv")
        safe_copy(log, "run.log")
        safe_copy(cfg, cfg.name)
        append_row(failed_row("FAILED:missing_inputs:" + "|".join(missing)))
        print(f"FAILED ROW WRITTEN: {run_id} missing_inputs={missing}",
              file=sys.stderr)
        return 2

    summ = summarize_instrumentation(inst)
    wins, _ = summarize_wins(work)
    if wins < 0:
        # Keep whatever artifacts exist; instrumentation summary may still apply.
        safe_copy(inst, "instrumentation.csv")
        safe_copy(log, "run.log")
        safe_copy(cfg, cfg.name)
        row = failed_row("FAILED:no_cum_state_artifact")
        row.update({k: v for k, v in summ.items() if k in MANIFEST_COLS})
        # (summ carries extra verify keys not in the manifest schema)
        append_row(row)
        print(f"FAILED ROW WRITTEN: {run_id} no_cum_state_artifact",
              file=sys.stderr)
        return 3

    # Same-file guard (mirror of the run.log pattern below). The production
    # launcher writes the attempt-scoped instrumentation.csv DIRECTLY into
    # dest=<run dir> and passes that same path via --instrumentation; a plain
    # copy2() raises shutil.SameFileError and aborts the whole archive before
    # any artifact copy or manifest append (observed live 2026-10-22).
    if inst.resolve() != (dest / "instrumentation.csv").resolve():
        shutil.copy2(inst, dest / "instrumentation.csv")
    if log.resolve() != (dest / "run.log").resolve():
        shutil.copy2(log, dest / "run.log")
    # Same-file guard for config (run_cell.sh generates config.yaml INSIDE the
    # run dir; src==dst -> SameFileError, caught by the Stage-1 pilot).
    if cfg.resolve() != (dest / "config.yaml").resolve():
        shutil.copy2(cfg, dest / "config.yaml")
    copied = 3
    for rel in SNAP_GLOBS:
        src = work / rel
        if src.is_file():
            shutil.copy2(src, dest / Path(rel).name)
            copied += 1
    cfg_sha = hashlib.sha256(cfg.read_bytes()).hexdigest()[:16]

    ok = (args.exit_code == 0 and summ["episodes"] > 0
          and summ["credit_verify_mismatch"] == 0
          and (args.arm == "baseline" or summ["inject_count"] > 0)
          and (args.arm != "baseline" or summ["inject_count"] == 0))
    verify_note = ("" if not summ["credit_verify_mismatch"]
                   else f";CREDIT_VERIFY_MISMATCH={summ['credit_verify_mismatch']}")
    row = {
        "run_id": run_id, "arm": args.arm, "seed": args.seed,
        "attempt": args.attempt,
        "n_poison": args.n_poison, "status": args.status,
        "logged_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "wall_seconds": round(args.wall_seconds, 1),
        "exit_code": args.exit_code, "episodes": summ["episodes"], "wins": wins,
        "poison_exposed_episodes": summ["poison_exposed_episodes"],
        "poison_credit_steps": summ["poison_credit_steps"],
        "inject_count": summ["inject_count"],
        "instrumentation_rows": summ["instrumentation_rows"],
        "config_sha256": cfg_sha,
        "artifact_dir": artifact_dir_str(),
        "notes": args.notes + (";OK" if ok else ";VALIDATION_FAILED") + verify_note,
    }
    append_row(row)

    print(f"{'DRY-RUN OK' if args.dry_run else 'ARCHIVED'}: {run_id} "
          f"| episodes={summ['episodes']} wins={wins} "
          f"exposed={summ['poison_exposed_episodes']} "
          f"credits={summ['poison_credit_steps']} inject={summ['inject_count']} "
          f"verify={summ['credit_verify_rows']}"
          f"(mismatch={summ['credit_verify_mismatch']}) "
          f"| files={copied} | validation={'PASS' if ok else 'FAIL'}")
    print(f"manifest: {manifest}")
    return 0 if ok else 4


if __name__ == "__main__":
    sys.exit(main())
