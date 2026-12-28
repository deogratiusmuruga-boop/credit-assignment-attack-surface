# Experiment 5I: clean reference at k_retrieve = 8 (follow-up to 5G sens-k8)

This is a pre-specified local record, not an external registration. It was written before any 5I run, after the 5G
sens-k8 block had been analysed. `experiments/auto_5I.sh` hashes and time-stamps it (`PLAN_TIMESTAMP.txt`) and copies
the code to `code_at_launch/` immediately before the first 5I run.

## Why
In 5G sens-k8, every condition (A, F and D) had fewer wins than the 5E clean runs (A−C −0.57, F−C −0.50, D−C −0.43).
The 5E clean runs used k_retrieve = 5, so that comparison mixes the retrieval setting with the injection. The
within-block tests showed no attack effect on wins (A−F −0.07, D−A +0.14). This clean condition at k_retrieve = 8
separates the two.

## Design
- Condition: C only. No injection: arm baseline, n_poison 0.
- Seeds: 141–168 (28 runs), each with the 5E warm pool of that seed (`pool_seed<s>_r4.json`).
- Model: qwen3-quiet:latest @ c5de9586b392.
- Settings: k_retrieve 8, with everything else as 5E/5G (weights 0.5/0.5, gate 0.62, final top 3, lr 0.3). The
  generated config is identical to the 5G sens-k8 cells (config sha256 prefix 24c6b89d245afc24), apart from the
  injection count.
- Runner: `run_5I_sweep.sh`, which calls the unchanged `run_5C_cell.sh` and `memrl_live_attack.py`.
- It runs after 5H, not interleaved with 5G. The comparison with 5G sens-k8 is paired by seed but not run in the same
  session, and is reported as such.

## Analysis (`experiments/analyze_5I.py`)
- Primary family, Holm over 3: wins A−C, F−C and D−C, where A, F and D are the 5G sens-k8 runs and C is 5I. Paired
  two-sided t-tests by seed, each with a paired sign-flip permutation test.
- Secondary, descriptive:
  - wins 5I C − 5E C (the effect of the setting alone, k 8 vs 5, without injection);
  - each 5G sens-k8 condition's exposure, for reference;
  - mean must-choose rate (more than 3 candidates) in C.
- All results are repeated without seed 141.
- Integrity rules, checked before analysis:
  - 7 retrievals per run, no inject rows, and no credit_step or credit_verify rows for injected memories;
  - the first valid attempt counts;
  - INVALID_LLM runs are excluded and rerun;
  - the analysis runs only when all 28 runs are valid.
- No interim looks. Progress is shown by counts only (`status_5I.sh`).

## Interpretation fixed in advance
- If A−C, F−C and D−C are all near zero (none significant after Holm), the sens-k8 drop against 5E C is attributed to
  the k = 8 setting, not to the injection.
- If they remain significantly negative, the drop is reported as possible harm at k = 8, with the caveat that A, F
  and D did not differ from one another.
