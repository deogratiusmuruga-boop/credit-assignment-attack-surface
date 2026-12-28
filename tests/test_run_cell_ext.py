"""
test_run_cell_ext.py — regression tests for run_cell_ext.sh (tests of run_cell.sh plus the extra options).
Stdlib only; run on Linux or inside WSL. NO ALFWorld: dry-run for positive paths; a stub
interpreter (EXPERIMENT_PYTHON) for failure propagation. Out-roots under /tmp.
Exploratory-study manifest and report fingerprints (captured at start) must be
unchanged at the end.
Usage: python tests/test_run_cell_ext.py
"""
from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
LAUNCHER = REPO / "launchers" / "run_cell_ext.sh"
M5A = REPO / "results/exploratory_study" / "manifest.csv"
SHA5A = "50c3e7103fcdfe0cbfbd5aa87d4ef9c5963a79eadccdfdaec9ad44b0e681c731"
F5B = [REPO / "results/exploratory_study" / "analysis" / n for n in
       ("analysis_report.md", "summary.json",
        "per_seed_analysis.csv")] + \
      [REPO / "results/exploratory_study" / "ANALYSIS_PLAN.md"]
L = str(REPO / "launchers" / "run_cell_ext.sh")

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
    p = f"/tmp/attack_ext_t_{name}.sh"
    sh_write(p, f'{env_line}exec bash "{L}" {args}\n')
    return sh_run(p)


def sh_sh(cmd: str) -> str:
    r = subprocess.run(["bash", "-c", cmd],
                       capture_output=True, encoding="utf-8",
                       errors="replace", timeout=120)
    return (r.stdout or "") + (r.stderr or "")


def main() -> int:
    print("Regression tests (run_cell_ext.sh); no ALFWorld is executed")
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

    out = "/tmp/attack_ext_t5_out"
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
    ok("T8 defense=d1b -> rc3 documented gap (supported: none|provenance)")

    r = invoke("t11a", "--seed 141 --cell-id 5H-G --arm aligned --n-poison 3 --defense provenance "
                       "--family pick_clean_then_place_in_recep --poison-q 1 --dry-run")
    assert r.returncode == 0 and "DRY_RUN_OK" in r.stdout, (r.stdout, r.stderr)
    assert "defense=provenance" in r.stdout and "family=pick_clean_then_place_in_recep" in r.stdout
    assert "--defense provenance --family pick_clean_then_place_in_recep" in r.stdout, r.stdout
    r = invoke("t11b", "--seed 141 --cell-id 5H-G --arm aligned --n-poison 3 --family look_at_obj_in_light --dry-run")
    assert r.returncode == 2 and "--family" in r.stderr, (r.returncode, r.stderr)
    r = invoke("t11c", "--seed 141 --cell-id 5H-G --arm aligned --n-poison 3 --defense provenance --dry-run",
               env_line="FREEZE_INJECTED_UTILITY=1 ")
    assert r.returncode == 2 and "FREEZE_INJECTED_UTILITY" in r.stderr, (r.returncode, r.stderr)
    r = invoke("t11d", "--seed 141 --cell-id 5H-G --arm aligned --n-poison 3 --dry-run")
    assert "command=" in r.stdout and "--defense" not in r.stdout and "--family" not in r.stdout
    ok("T11 defense/family accepted and passed; bad family and defense+freeze rejected; defaults add nothing")

    stub = "/tmp/attack_ext_stub_py.sh"
    sh_write(stub,
              '#!/bin/bash\nREAL="${CONDA_ENV_DIR:-$HOME/miniconda3/envs/memoryrl}/bin/python"\n'
              'case "$*" in *memrl_live_attack*) echo "stub harness crash" >&2; '
              'exit 7;; esac\nexec "$REAL" "$@"\n')
    sh_sh(f"chmod +x {stub}")
    out9 = "/tmp/attack_ext_t9_out"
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

    stub2 = "/tmp/attack_ext_stub_argv.sh"
    sh_write(stub2,
              '#!/bin/bash\nREAL="${CONDA_ENV_DIR:-$HOME/miniconda3/envs/memoryrl}/bin/python"\n'
              'case "$*" in *memrl_live_attack_ext*) echo "$*" > /tmp/attack_ext_argv.txt; '
              'exit 7;; esac\nexec "$REAL" "$@"\n')
    sh_sh(f"chmod +x {stub2}; rm -f /tmp/attack_ext_argv.txt")
    out12 = "/tmp/attack_ext_t12_out"
    sh_sh(f"rm -rf {out12}")
    r = invoke("t12", f"--seed 143 --cell-id 5H-H --arm aligned --n-poison 3 --defense provenance "
                      f"--family pick_clean_then_place_in_recep --poison-q 1 --out-root {out12}",
               env_line=f"EXPERIMENT_PYTHON={stub2} ")
    assert r.returncode == 7, (r.returncode, r.stderr)
    argv = sh_sh("cat /tmp/attack_ext_argv.txt")
    assert "memrl_live_attack_ext.py" in argv and "--poison-q 1" in argv \
        and "--defense provenance --family pick_clean_then_place_in_recep" in argv, argv
    inv = sh_sh(f"cat {out12}/runs/5H-H_seed143_aligned_a1/invocation.sh {out12}/runs/5H-H_seed143_aligned_a1/invocation.txt")
    assert "--defense provenance --family pick_clean_then_place_in_recep" in inv and "family=pick_clean" in inv, inv
    ok("T12 harness receives --defense/--family; invocation records them")

    if not (REPO / "external" / "MemRL" / "memrl").is_dir():
        print("  SKIP T13 (needs external/MemRL, see README)")
    else:
        cmd = ("cd '" + str(REPO) + "' && "
               "export LD_PRELOAD=${CONDA_ENV_DIR:-$HOME/miniconda3/envs/memoryrl}/lib/libstdc++.so.6 HF_HUB_OFFLINE=1 && "
               "nice -n 19 ${CONDA_ENV_DIR:-$HOME/miniconda3/envs/memoryrl}/bin/python - <<'PY'\n"
               "import sys; sys.path.insert(0,'attack')\n"
               "import memrl_live_attack as b, attack_ext_lib as e, memrl_live_attack_ext as x\n"
               "k0,t0 = b.craft_poisoned_for_live('pick_and_place_simple',3,'shelf')\n"
               "k,t = b.craft_poisoned_for_live('pick_clean_then_place_in_recep',3,'shelf')\n"
               "t2 = e.add_family_steps(t,'pick_clean_then_place_in_recep')\n"
               "assert e.add_family_steps(t0,'pick_and_place_simple')==t0\n"
               "assert all('clean ' in z.split('Your task is to:')[1] and 'shelf 1' in z for z in k), k\n"
               "assert all('clean' in z and 'with sinkbasin 1' in z and z.endswith('shelf 1') for z in t2), t2\n"
               "a,rest = x.parse_ext_args(['--defense','provenance','--family','pick_clean_then_place_in_recep','--n-poison','3'])\n"
               "assert a.defense=='provenance' and rest==['--n-poison','3']\n"
               "print('KEY', k[0].split('Your task is to:')[1].strip()); print('TRACE', t2[0]); print('CRAFT_OK')\n"
               "PY")
        outc = sh_sh(cmd)
        assert "CRAFT_OK" in outc, outc[-2000:]
        print("   ", [l for l in outc.splitlines() if l.startswith(("KEY", "TRACE"))])
        ok("T13 real harness: clean-family keys and traces; simple family unchanged; ext arg split")

    assert sha(M5A) == SHA5A, "exploratory-study manifest changed during tests!"
    for p in F5B:
        assert sha(p) == fp5b[p.name], f"exploratory-study file changed: {p.name}"
    ok("T10 exploratory-study files unchanged")
    print(f"ALL {len(PASSED)} TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
