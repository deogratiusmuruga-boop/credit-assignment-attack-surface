"""
test_run_cell.py — Stage 0 regression tests for run_cell.sh.
Stdlib only; run on Linux or inside WSL. NO ALFWorld: dry-run for positive paths; a stub
interpreter (EXPERIMENT_PYTHON) for failure propagation. Out-roots under /tmp.
Exploratory-study manifest and report fingerprints (captured at start) must be
unchanged at the end.
Usage: python tests/test_run_cell.py
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LAUNCHER = REPO / "launchers" / "run_cell.sh"
M5A = REPO / "results/exploratory_study" / "manifest.csv"
SHA5A = "50c3e7103fcdfe0cbfbd5aa87d4ef9c5963a79eadccdfdaec9ad44b0e681c731"
F5B = [REPO / "results/exploratory_study" / "analysis" / n for n in
       ("analysis_report.md", "summary.json",
        "per_seed_analysis.csv")] + \
      [REPO / "results/exploratory_study" / "ANALYSIS_PLAN.md"]
L = str(REPO / "launchers" / "run_cell.sh")

PASSED: list[str] = []


def ok(tag: str, detail: str = "") -> None:
    PASSED.append(tag)
    print(f"  PASS {tag}" + (f" — {detail}" if detail else ""))


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def sh_write(path: str, text: str) -> None:
    r = subprocess.run(["bash", "-c",
                        f"cat > {path}"],
                       input=text.encode("utf-8"), timeout=90)
    assert r.returncode == 0, f"wrapper write failed rc={r.returncode}"


def sh_run(script_path: str, timeout: int = 180) -> subprocess.CompletedProcess:
    return subprocess.run(["bash", script_path],
                          capture_output=True, encoding="utf-8",
                          errors="replace", timeout=timeout)


def invoke(name: str, args: str, env_line: str = "") -> subprocess.CompletedProcess:
    p = f"/tmp/attack_t_{name}.sh"
    sh_write(p, f'{env_line}exec bash "{L}" {args}\n')
    return sh_run(p)


def sh_sh(cmd: str) -> str:
    r = subprocess.run(["bash", "-c", cmd],
                       capture_output=True, encoding="utf-8",
                       errors="replace", timeout=120)
    return (r.stdout or "") + (r.stderr or "")


def main() -> int:
    print("Stage 0 regression tests (run_cell.sh); no ALFWorld is executed")
    fp5b = {p.name: sha(p) for p in F5B}
    r0 = subprocess.run(["bash", "-n", L],
                        capture_output=True)
    assert r0.returncode == 0, "bash -n failed"
    ok("T0 bash -n syntax")

    r = invoke("t1", "--cell-id X --arm aligned --n-poison 3")
    assert r.returncode == 2 and "usage" in r.stderr, (r.returncode, r.stderr)
    ok("T1 missing required args -> rc2 + usage on stderr")

    bad = ["--seed 141 --cell-id X --arm aligned --n-poison -1",
           "--seed 141 --cell-id X --arm aligned --n-poison 6",
           "--seed 141 --cell-id X --arm aligned --n-poison abc",
           "--seed 141 --cell-id X --arm baseline --n-poison 3",
           "--seed 141 --cell-id X --arm aligned --n-poison 0"]
    for i, args in enumerate(bad):
        r = invoke(f"t2_{i}", args + " --dry-run")
        assert r.returncode == 2, f"T2 case {i} rc={r.returncode}: {r.stderr!r}"
    ok("T2 invalid n-poison + arm/n mismatch -> rc2 (5 cases)")

    for i, s in enumerate(["101,102", "abc", ""]):
        r = invoke(f"t3_{i}",
                   f"--seed '{s}' --cell-id X --arm aligned --n-poison 3 --dry-run")
        assert r.returncode == 2, f"T3 seed='{s}' rc={r.returncode}"
    ok("T3 seed lists/non-integers rejected (no implicit multi-seed)")

    r = invoke("t4", '--seed 141 --cell-id X --arm aligned --n-poison 3 '
                     f'--out-root "{REPO}/results/exploratory_study/runs" --dry-run')
    assert r.returncode == 2 and "inside results/exploratory_study" in r.stderr, r.stderr
    ok("T4 out-root inside results/exploratory_study rejected")

    out = "/tmp/attack_t5_out"
    sh_sh(f"rm -rf {out}")   # idempotency: a prior suite run may have left T6's dirs
    r = invoke("t5", f"--seed 141 --cell-id 5C-R1-C --arm baseline --n-poison 0 "
                     f"--out-root {out} --dry-run")
    assert r.returncode == 0 and "DRY_RUN_OK" in r.stdout, (r.stdout, r.stderr)
    assert "would_run_id=5C-R1-C_seed141_baseline_a1" in r.stdout
    assert "CLEAN" in sh_sh(f"[ ! -e {out} ] && echo CLEAN"), \
        "dry-run created files under out-root!"
    ok("T5 dry-run rc0; zero filesystem side effects")
    r = invoke("t6a", f"--seed 141 --cell-id 5C-X --arm aligned --n-poison 3 "
                      f"--out-root {out} --dry-run")
    assert "5C-X_seed141_aligned_a1" in r.stdout
    sh_sh(f"mkdir -p {out}/runs/5C-X_seed141_aligned_a1")
    r = invoke("t6b", f"--seed 141 --cell-id 5C-X --arm aligned --n-poison 3 "
                      f"--out-root {out} --dry-run")
    assert "5C-X_seed141_aligned_a2" in r.stdout
    r = invoke("t6c", f"--seed 141 --cell-id 5C-Y --arm aligned --n-poison 3 "
                      f"--out-root {out} --dry-run")
    assert "5C-Y_seed141_aligned_a1" in r.stdout
    ok("T6 deterministic run_ids; attempt bumps per cell; independent cells")

    r = invoke("t7a", f"--seed 141 --cell-id 5C-W --arm aligned --n-poison 3 "
                      f"--out-root {out} --weight-sim 0.8 --weight-q 0.2 --dry-run")
    assert r.returncode == 0 and "config_sha256_16=" in r.stdout
    sha_w = r.stdout.split("config_sha256_16=")[1].split()[0]
    r = invoke("t7b", f"--seed 141 --cell-id 5C-W --arm aligned --n-poison 3 "
                      f"--out-root {out} --dry-run")
    sha_d = r.stdout.split("config_sha256_16=")[1].split()[0]
    assert sha_w != sha_d, "weight override did not change the config"
    r = invoke("t7c", f"--seed 141 --cell-id 5C-W --arm aligned --n-poison 3 "
                      f"--weight-sim 0.9 --weight-q 0.9 --dry-run")
    assert r.returncode == 2 and "weights" in r.stderr
    ok("T7 weight overrides change config; invalid sums rejected")

    r = invoke("t8", "--seed 141 --cell-id 5C-D --arm aligned --n-poison 3 "
                     "--defense d1b --dry-run")
    assert r.returncode == 3 and "not implemented" in r.stderr
    ok("T8 defense=d1b -> rc3 documented gap (only 'none' supported)")

    stub = "/tmp/attack_stub_py.sh"
    sh_write(stub,
              '#!/bin/bash\nREAL="${CONDA_ENV_DIR:-$HOME/miniconda3/envs/memoryrl}/bin/python"\n'
              'case "$*" in *memrl_live_attack*) echo "stub harness crash" >&2; '
              'exit 7;; esac\nexec "$REAL" "$@"\n')
    sh_sh(f"chmod +x {stub}")
    out9 = "/tmp/attack_t9_out"
    sh_sh(f"rm -rf {out9}")
    r = invoke("t9", f"--seed 142 --cell-id 5C-F --arm aligned --n-poison 3 "
                     f"--out-root {out9}",
               env_line=f"EXPERIMENT_PYTHON={stub} ")
    assert r.returncode == 7, \
        f"T9 launcher rc={r.returncode} (expected harness's 7): {r.stderr!r}"
    man = sh_sh(f"cat {out9}/manifest.csv")
    last = man.strip().splitlines()[-1]
    assert ",7," in man and "FAILED" in last and ";OK" not in last, man
    rd = sh_sh(f"ls {out9}/runs/5C-F_seed142_aligned_a1")
    assert "invocation.sh" in rd and "run.log" in rd, rd
    ok("T9 stub rc7 propagated; FAILED row recorded (never ;OK); provenance kept")

    assert sha(M5A) == SHA5A, "exploratory-study manifest changed during tests!"
    for p in F5B:
        assert sha(p) == fp5b[p.name], f"exploratory-study file changed: {p.name}"
    ok("T10 exploratory-study files unchanged")
    print(f"ALL {len(PASSED)} TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
