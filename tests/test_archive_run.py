"""
test_archive_run.py — synthetic regression tests for the
attempt-identity infrastructure corrections.
Stdlib-only; no ALFWorld, no model calls, no writes to results/exploratory_study/manifest.csv
or results/exploratory_study/runs/ (all archiving tests use throwaway temp destinations).

Covers (approved correction list):
  T1 valid-run archiving: behavior unchanged (rc 0, ;OK, exact summaries,
     attempt + run_id recorded in manifest)
  T2 stale-CSV protection: missing attempt-scoped instrumentation -> -1
     sentinel row; the legacy shared results/memrl_live_attack_log.csv is
     never read (its bytes are hash-checked before/after)
  T3 missing cum_state artifact -> FAILED:no_cum_state_artifact, wins=-1
  T4 failed attempt then successful retry: distinct attempt dirs; the failed
     attempt's artifacts stay byte-identical; both manifest rows present
  T5 collision guard: reusing an already-archived run_id aborts (rc 5)
     without overwriting anything
  T6 credit_verify.match numeric-safe: "1" and "1.0" both validate; a real
     mismatch (0.0) -> VALIDATION_FAILED + ;CREDIT_VERIFY_MISMATCH=1, rc 4
  T7 single-instance guard: lock held -> second launcher invocation aborts
     (rc 1) with no runs launched; lock free -> rc 0; runs/ untouched.
     If an EXTERNAL holder (e.g. the live launcher) holds
     the lock, the locked-abort phases still run and the free phase is
     reported as SKIP (suite does not fail because the real launcher lives).
  T8 production same-file wiring (regression for the 2026-10-22
     shutil.SameFileError): --instrumentation and --runlog ALREADY live in
     runs/<run_id>/ (the launcher's attempt-scoped paths). The archiver must
     complete rc 0 without SameFileError, keep the original bytes intact,
     write a correct ;OK manifest row, and still rc-5 on re-archival.

Usage: python tests/test_archive_run.py
"""
from __future__ import annotations

import csv
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
ARCHIVER = REPO / "attack" / "archive_run.py"
LAUNCHER = REPO / "launchers" / "run_exploratory_study.sh"
R5A = REPO / "results/exploratory_study"
LOCK_DIR = REPO / "new_runs/exploratory_study"  # where the launcher writes and locks
LEGACY_CSV = REPO / "results" / "memrl_live_attack_log.csv"

PASSED: list[str] = []


def ok(tag: str, detail: str = "") -> None:
    PASSED.append(tag)
    print(f"  PASS {tag}" + (f" — {detail}" if detail else ""))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def tree_sha(d: Path) -> dict[str, str]:
    return {p.name: sha(p) for p in sorted(d.rglob("*")) if p.is_file()}


def write_inst(path: Path, match: str = "1.0", rows: int = 7) -> None:
    """Minimal instrumentation CSV exercising every event the archiver counts.
    2 retrieves (no exposure), 1 inject, 2 credit_step, 1 credit_verify."""
    lines = ["event,match,poisoned_retrieved",
             "retrieve,,0.0", "retrieve,,0.0", "inject,,",
             "credit_step,,", "credit_step,,",
             f"credit_verify,{match},"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines[:rows]) + "\n", encoding="utf-8")


def make_fixture(tmp: Path, inst: bool = True, cum: bool = True,
                 match: str = "1.0") -> dict[str, Path]:
    work = tmp / "work"
    loc = work / "results" / "alfworld_attack" / "snapshot" / "1" / "local_cache"
    loc.mkdir(parents=True, exist_ok=True)
    if cum:
        (loc / "cum_state.json").write_text(
            '{"success_ids": ["g1", "g2"]}', encoding="utf-8")
    inst_p = tmp / "instrumentation.csv"       # attempt-scoped input
    if inst:
        write_inst(inst_p, match=match)
    runlog = tmp / "run.log"
    runlog.write_text("fake harness log\n", encoding="utf-8")
    cfg = tmp / "seed_999.yaml"
    cfg.write_text("experiment:\n  random_seed: 999\n", encoding="utf-8")
    return {"work": work, "inst": inst_p, "log": runlog, "cfg": cfg}


def run_archiver(fx: dict[str, Path], tmp: Path, run_id: str, attempt: str,
                 dest: Path, manifest: Path) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, str(ARCHIVER),
         "--arm", "aligned", "--seed", "999", "--n-poison", "3",
         "--attempt", attempt, "--run-id", run_id, "--notes", "aligned",
         "--workdir", str(fx["work"]), "--instrumentation", str(fx["inst"]),
         "--runlog", str(fx["log"]), "--config", str(fx["cfg"]),
         "--exit-code", "0", "--wall-seconds", "1.0", "--status", "real",
         "--dest", str(dest), "--manifest", str(manifest)],
        capture_output=True, encoding="utf-8", errors="replace")


def read_manifest(m: Path) -> list[dict]:
    return list(csv.DictReader(open(m, newline="", encoding="utf-8")))


def t1_valid(tmp: Path) -> dict:
    """Valid run archives exactly as before the corrections."""
    dest, m = tmp / "runs", tmp / "manifest.csv"
    fx = make_fixture(tmp)
    r = run_archiver(fx, tmp, "aligned_seed999_real_a1", "1", dest, m)
    assert r.returncode == 0, f"T1 rc={r.returncode}: {r.stderr}"
    d = dest / "aligned_seed999_real_a1"
    for name in ("instrumentation.csv", "run.log", "config.yaml", "cum_state.json"):
        assert (d / name).is_file(), f"T1 missing {name}"
    rows = read_manifest(m)
    assert len(rows) == 1
    row = rows[0]
    assert row["notes"] == "aligned;OK", row["notes"]
    assert (row["run_id"], row["arm"], row["seed"], row["attempt"]) == \
        ("aligned_seed999_real_a1", "aligned", "999", "1")
    assert (row["episodes"], row["wins"], row["poison_credit_steps"],
            row["inject_count"], row["instrumentation_rows"]) == \
        ("2", "2", "2", "1", "6")
    assert row["config_sha256"] == sha(fx["cfg"])[:16]
    assert "validation=PASS" in r.stdout and "mismatch=0" in r.stdout
    ok("T1 valid-run archiving unchanged", "rc0 ;OK exact summaries + attempt recorded")


def t2_stale_csv(tmp: Path) -> None:
    """Missing attempt-scoped instrumentation -> -1 row; legacy CSV unread."""
    legacy_hash = sha(LEGACY_CSV) if LEGACY_CSV.is_file() else None
    dest, m = tmp / "runs", tmp / "manifest.csv"
    fx = make_fixture(tmp, inst=False)          # harness never wrote its file
    assert not fx["inst"].is_file()
    r = run_archiver(fx, tmp, "aligned_seed999_real_a2", "2", dest, m)
    assert r.returncode == 2, f"T2 rc={r.returncode}: {r.stderr}"
    row = read_manifest(m)[0]
    assert row["episodes"] == row["poison_exposed_episodes"] == \
        row["poison_credit_steps"] == row["inject_count"] == "-1"
    assert "FAILED:missing_inputs" in row["notes"]
    assert not (dest / "aligned_seed999_real_a2" / "cum_state.json").exists()
    if legacy_hash is not None:
        assert sha(LEGACY_CSV) == legacy_hash, "legacy CSV was touched!"
    ok("T2 stale-CSV protection", "-1 sentinels; legacy shared CSV never read")


def t3_missing_cum_state(tmp: Path) -> None:
    """Missing cum_state -> FAILED:no_cum_state_artifact, wins=-1, rc 3."""
    dest, m = tmp / "runs", tmp / "manifest.csv"
    fx = make_fixture(tmp, cum=False)
    r = run_archiver(fx, tmp, "aligned_seed999_real_a3", "3", dest, m)
    assert r.returncode == 3, f"T3 rc={r.returncode}: {r.stderr}"
    row = read_manifest(m)[0]
    assert row["wins"] == "-1" and row["episodes"] == "2"
    assert "FAILED:no_cum_state_artifact" in row["notes"]
    assert (dest / "aligned_seed999_real_a3" / "instrumentation.csv").is_file()
    ok("T3 missing cum_state", "wins=-1 sentinel + real partial summaries")


def t4_fail_then_retry(tmp: Path) -> None:
    """Failed attempt then retry: distinct dirs, earlier evidence untouched."""
    dest, m = tmp / "runs", tmp / "manifest.csv"
    fx_bad = make_fixture(tmp / "a1", cum=False)
    r1 = run_archiver(fx_bad, tmp / "a1", "aligned_seed999_real_a1", "1", dest, m)
    assert r1.returncode == 3
    d1 = dest / "aligned_seed999_real_a1"
    before = tree_sha(d1)
    assert before, "failed attempt left no artifacts"
    fx_ok = make_fixture(tmp / "a2")
    r2 = run_archiver(fx_ok, tmp / "a2", "aligned_seed999_real_a2", "2", dest, m)
    assert r2.returncode == 0, f"T4 retry rc={r2.returncode}: {r2.stderr}"
    assert tree_sha(d1) == before, "attempt-1 artifacts changed after retry!"
    assert (dest / "aligned_seed999_real_a2" / "cum_state.json").is_file()
    rows = read_manifest(m)
    assert len(rows) == 2
    assert rows[0]["run_id"] != rows[1]["run_id"]
    assert (rows[0]["attempt"], rows[1]["attempt"]) == ("1", "2")
    assert "VALIDATION_FAILED" in rows[0]["notes"] and rows[1]["notes"].endswith(";OK")
    ok("T4 fail-then-retry", "distinct attempt dirs; attempt-1 bytes identical")


def t5_collision_guard(tmp: Path) -> None:
    """Reusing an archived run_id aborts (rc 5) without overwriting."""
    dest, m = tmp / "runs", tmp / "manifest.csv"
    fx = make_fixture(tmp)
    r1 = run_archiver(fx, tmp, "aligned_seed999_real_a1", "1", dest, m)
    assert r1.returncode == 0
    d = dest / "aligned_seed999_real_a1"
    before = tree_sha(d)
    rows_before = read_manifest(m)
    # same run_id again (would have overwritten under the old archiver):
    r2 = run_archiver(fx, tmp, "aligned_seed999_real_a1", "1", dest, m)
    assert r2.returncode == 5, f"T5 rc={r2.returncode}: {r2.stderr}"
    assert "refusing to overwrite" in r2.stderr
    assert tree_sha(d) == before, "collision guard failed to protect artifacts!"
    assert read_manifest(m) == rows_before, "collision wrote a manifest row!"
    ok("T5 collision guard", "rc 5; artifacts and manifest untouched")


def t6_match_typing(tmp: Path) -> None:
    """credit_verify.match numeric-safe: '1' and '1.0' pass; 0.0 fails."""
    dest, m = tmp / "runs", tmp / "manifest.csv"
    fx_int = make_fixture(tmp / "int", match="1")
    r_int = run_archiver(fx_int, tmp / "int", "aligned_seed999_real_a1", "1", dest, m)
    assert r_int.returncode == 0, f"T6 int-style rc={r_int.returncode}: {r_int.stderr}"
    assert read_manifest(m)[0]["notes"] == "aligned;OK"
    fx_bad = make_fixture(tmp / "bad", match="0.0")
    r_bad = run_archiver(fx_bad, tmp / "bad", "aligned_seed999_real_a2", "2", dest, m)
    assert r_bad.returncode == 4, f"T6 mismatch rc={r_bad.returncode}: {r_bad.stderr}"
    row = read_manifest(m)[1]
    assert "VALIDATION_FAILED" in row["notes"]
    assert ";CREDIT_VERIFY_MISMATCH=1" in row["notes"], row["notes"]
    ok("T6 match numeric-safe", "'1' passes (no false mismatch); 0.0 -> rc4 + marker")


def t7_single_instance(tmp: Path) -> None:
    """Lock held -> second launcher aborts rc1; free -> rc0; runs/ untouched."""
    def as_path(p: Path) -> str:
        return str(p)

    # commands travel INSIDE /tmp wrapper scripts instead of argv.
    def sh_write(path: str, text: str) -> None:
        # binary stdin: Windows text-mode would CRLF-translate the newline and
        # embed '\r' in the wrapper's filename argument
        r = subprocess.run(["bash", "-c",
                            f"cat > {path}"],
                           input=text.encode("utf-8"), timeout=90)
        assert r.returncode == 0, f"wrapper write failed rc={r.returncode}"

    def sh_bash(script: str, timeout: int = 240) -> subprocess.CompletedProcess:
        return subprocess.run(
            ["bash", script],
            capture_output=True, encoding="utf-8", errors="replace",
            timeout=timeout)

    (LOCK_DIR / "runs").mkdir(parents=True, exist_ok=True)
    wlock, wlaunch = as_path(LOCK_DIR / ".launch.lock"), as_path(LAUNCHER)
    sh_write("/tmp/attack_t7_holder.sh",
              f'exec 9>"{wlock}" && flock 9 && exec sleep 120\n')
    sh_write("/tmp/attack_t7_invoke.sh",
              f'SEEDS="" bash "{wlaunch}"\n')   # empty SEEDS -> zero loop iterations
    runs_before = sorted(q.name for q in (LOCK_DIR / "runs").iterdir())
    holder = subprocess.Popen(
        ["bash", "/tmp/attack_t7_holder.sh"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        time.sleep(10)  # lock acquisition
        r1 = sh_bash("/tmp/attack_t7_invoke.sh")
        assert r1.returncode == 1, \
            f"T7 locked rc={r1.returncode}: out={r1.stdout!r} err={r1.stderr!r}"
        assert "ABORT" in r1.stderr and "EXPLORATORY_STUDY_COMPLETE" not in r1.stdout
    finally:
        holder.terminate()
        try:
            holder.wait(timeout=15)
        except Exception:
            pass
    time.sleep(3)
    # Is the REAL lock held by an external process (the live/paused launcher)?
    # If so, the free-phase cannot be exercised without disturbing it — skip
    # that phase honestly instead of failing.
    sh_write("/tmp/attack_t7_probe.sh", f'fuser "{wlock}" 2>/dev/null || true\n')
    ext_held = sh_bash("/tmp/attack_t7_probe.sh").stdout.strip() != ""
    r2 = sh_bash("/tmp/attack_t7_invoke.sh")
    if ext_held:
        assert r2.returncode == 1 and "ABORT" in r2.stderr, \
            f"T7 external-held rc={r2.returncode}: out={r2.stdout!r} err={r2.stderr!r}"
        note = "locked->abort rc1 (external holder); free-phase SKIP (live launcher holds lock)"
    else:
        assert r2.returncode == 0 and "EXPLORATORY_STUDY_COMPLETE" in r2.stdout, \
            f"T7 free rc={r2.returncode}: out={r2.stdout!r} err={r2.stderr!r}"
        note = "locked->abort rc1; free->rc0"
    runs_after = sorted(q.name for q in (LOCK_DIR / "runs").iterdir())
    assert runs_after == runs_before, "launcher lock test modified runs/!"
    ok("T7 single-instance guard", note + "; runs/ untouched")


def t8_production_samefile(tmp: Path) -> None:
    """Production wiring: instrumentation.csv AND run.log ALREADY exist at
    their destination paths inside runs/<run_id>/ when the archiver runs
    (the launcher's attempt-scoped INSTRUMENTATION_CSV + tee'd log).
    Regression for shutil.SameFileError observed live on 2026-10-22."""
    dest, m = tmp / "runs", tmp / "manifest.csv"
    rdir = dest / "aligned_seed9998_real_a1"
    rdir.mkdir(parents=True)
    inst = rdir / "instrumentation.csv"        # source IS the destination
    write_inst(inst, match="1.0")
    runlog = rdir / "run.log"
    runlog.write_text("harness done\n", encoding="utf-8")
    inst_before, log_before = sha(inst), sha(runlog)
    fx = make_fixture(tmp, inst=False)         # no separate tmp instrumentation
    fx["inst"], fx["log"] = inst, runlog       # production-style wiring
    r = run_archiver(fx, tmp, "aligned_seed9998_real_a1", "1", dest, m)
    assert r.returncode == 0, \
        f"T8 rc={r.returncode}: out={r.stdout!r} err={r.stderr!r}"
    assert "SameFileError" not in (r.stdout + r.stderr), "SameFileError resurfaced"
    assert sha(inst) == inst_before, "destination instrumentation.csv bytes changed!"
    assert sha(runlog) == log_before, "destination run.log bytes changed!"
    for name in ("instrumentation.csv", "run.log", "config.yaml", "cum_state.json"):
        assert (rdir / name).is_file(), f"T8 missing {name}"
    rows = read_manifest(m)
    assert len(rows) == 1, rows
    assert rows[0]["notes"] == "aligned;OK", rows[0]["notes"]
    assert rows[0]["artifact_dir"].endswith("aligned_seed9998_real_a1")
    assert (rows[0]["episodes"], rows[0]["wins"], rows[0]["inject_count"]) == \
        ("2", "2", "1")
    # Collision + failure safeguards still intact on this now-archived dir:
    r2 = run_archiver(fx, tmp, "aligned_seed9998_real_a1", "1", dest, m)
    assert r2.returncode == 5 and "refusing to overwrite" in r2.stderr, \
        f"T8 collision after recovery-archive rc={r2.returncode}"
    assert len(read_manifest(m)) == 1, "T8 re-archival appended a duplicate row!"
    assert sha(inst) == inst_before and sha(runlog) == log_before
    # T11 (Stage 1 pilot regression): config.yaml ALSO already in dest
    # (run_cell.sh generates it inside the run dir -> src==dst for cfg).
    rdir2 = dest / "aligned_seed9997_real_a1"
    rdir2.mkdir(parents=True)
    shutil.copy2(fx["cfg"], rdir2 / "config.yaml")
    inst2 = rdir2 / "instrumentation.csv"
    write_inst(inst2, match="1.0")
    runlog2 = rdir2 / "run.log"
    runlog2.write_text("harness done\n", encoding="utf-8")
    cfg2_before = sha(rdir2 / "config.yaml")
    fx2 = dict(fx)
    fx2["inst"], fx2["log"], fx2["cfg"] = inst2, runlog2, rdir2 / "config.yaml"
    r4 = run_archiver(fx2, tmp, "aligned_seed9997_real_a1", "1", dest, m)
    assert r4.returncode == 0 and "SameFileError" not in (r4.stdout + r4.stderr), \
        f"T11 rc={r4.returncode}: {r4.stderr!r}"
    assert sha(rdir2 / "config.yaml") == cfg2_before, "T11 config bytes changed!"
    assert read_manifest(m)[-1]["notes"] == "aligned;OK"
    r5 = run_archiver(fx2, tmp, "aligned_seed9997_real_a1", "1", dest, m)
    assert r5.returncode == 5 and "refusing to overwrite" in r5.stderr, \
        f"T11 collision rc={r5.returncode} (config in dest must stay protected)"
    assert sha(rdir2 / "config.yaml") == cfg2_before, "T11 re-arch changed config!"
    ok("T8 production same-file wiring",
       "inst+log already in dest -> rc0 ;OK, bytes intact; re-arch -> rc5")
    ok("T11 config-in-dest same-file",
       "config.yaml already in dest -> rc0, bytes intact, row ;OK; re-arch -> rc5")


def main() -> int:
    print("Archiver and launcher regression tests "
          f"(archiver={ARCHIVER.name}, launcher={LAUNCHER.name})")
    with tempfile.TemporaryDirectory(prefix="attack_test_") as td:
        t = Path(td)
        t1_valid(t / "t1")
        t2_stale_csv(t / "t2")
        t3_missing_cum_state(t / "t3")
        t4_fail_then_retry(t / "t4")
        t5_collision_guard(t / "t5")
        t6_match_typing(t / "t6")
        t7_single_instance(t / "t7")
        t8_production_samefile(t / "t8")
    print(f"ALL {len(PASSED)} TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
