# RQ1 Post-Sweep Integrity Audit (read-only, 2026-10-24)

Frozen sources: PHASE_5C_RESEARCH_DESIGN.md (RQ1), EXPERIMENT_MATRIX.csv rows 5C-R1-*, manifest sha256 53361a79356ba162…

Sweep: START 2026-10-23T04:48:04Z → COMPLETE 2026-10-24T08:44:05Z (27.9 h wall); 112 CELL_END rc=0; 0 failures.

- **PASS** — M1 manifest sha matches audited fingerprint: 53361a79356ba162fff984c36cf77d978da227471007318ed63edfa7e9a82629
- **PASS** — M2 exactly 112 data rows: rows=112
- **PASS** — M3 112 unique run_ids: unique=112
- **PASS** — M4 complete expected grid; no extras: missing=[] extra=[]
- **PASS** — M5 run_id/arm/n/attempt match cell definitions: scheme ok; status=real; exit=0; ;OK
- **PASS** — A1 all 112 archives: files, config sha, summaries == derivations: derived=112 mismatches=[]
- **PASS** — A2 credit_verify parity 100% (all runs): total verify rows=262, mismatches=0
- **PASS** — A3 zero config drift (normalized hash uniform over 112): groups={'7fddfd6b6902'}
- **PASS** — A4 matched task sets equal across 4 cells for all 28 seeds: bad_seeds=[]
- **PASS** — A5 sweep log: 112 rc=0 CELL_END + ARCHIVED/validation=PASS per run: archived=112 cell_end=112 rc0=112
- **PASS** — A6 frozen 5A manifest sha unchanged: 50c3e7103fcdfe0c
- **PASS** — A7 frozen 5B report hash unchanged: ce87408f0aba99ea
- **PASS** — A8 pilot excluded (no seed 9101 in RQ1 manifest): pilot separate

**AUDIT STATUS: PASS** (13 checks, 0 failures)

Note: the sweep workflow produced no checksum manifests; none are presented as original integrity evidence (file sha256s computed at audit time are recorded in RQ1_AUDIT_RESULTS.json).
