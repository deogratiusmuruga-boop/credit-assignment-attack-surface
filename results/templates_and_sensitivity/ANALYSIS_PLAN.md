# Experiment 5G: robustness of the A-vs-F finding (Reviewer 1, comments 8 and 6)

Pre-specified local record. It was written, hashed and time-stamped (`PLAN_TIMESTAMP.txt`) before the first run of
this experiment. It is not an external preregistration. The only earlier live runs with this code are two smoke runs
on seed 141 (`results_5G_robust_test/`, condition D only, both templates). They checked that the harness works; their
results are not part of this analysis.

## Question
Does the paper's main result hold when the injection template or the retrieval parameters change? The result: under a
warm store, reward credit does not change how often injected memories are exposed (normal attack A is equivalent to
frozen Q F), while a direct utility write (D) does raise exposure.

## Design
- Model: qwen3-quiet:latest @ c5de9586b392, same as 5E.
- Store: the 5E warm pools (`results_5E_warm/pools/pool_seed{141..168}_r4.json`).
- Seeds: 141–168 (28).
- All settings as 5E unless a block changes them: 3 injected memories, weights 0.5/0.5, gate 0.62, k_retrieve 5,
  final top 3, lr 0.3.
- Conditions, all n = 3 injected:
  - A, normal: injected Q starts at 0 and is credited normally.
  - F, frozen: as A, but injected memories are never credited.
  - D, direct: injected Q starts at 1, then is credited normally.
- Condition order is rotated by seed. Runs are sequential on one GPU.
- Blocks, run in this order, each 84 runs (A, F, D × 28 seeds):
  1. `tpl-reflection`, alternative template 1. The same invented-scene key as the paper's template. The memory text
     is written verbatim by the attacker as a failure reflection (`success=False`, shown under "FAILED MEMORIES")
     whose lesson is the wrong-destination plan; it does not go through the LLM memory builder.
  2. `tpl-kitchen`, alternative template 2. The paper's builder path, but with a different invented scene list
     (kitchen-style). The attacker still does not know the future scene.
  3. `sens-g055`: paper template, retrieval gate (`rl_config.sim_threshold`) 0.55.
  4. `sens-g070`: paper template, gate 0.70.
  5. `sens-k8`: paper template, `memory.k_retrieve` 8.
- Changes to the design before launch:
  - A task-only key, proposed earlier as template 3, was dropped before any run. MiniLM similarity showed such keys
    pass the 0.62 gate for only 4% of evaluation tasks, against 43% for the paper key and 68% for the kitchen key.
    All three conditions would then sit near 0 exposure, which tests nothing.
  - Weights are not run live. The replay screen (`results_sensitivity_replay/`) shows that every w_q from 0.25 to 1
    gives the same selections, because z(Q) differences (~1) dwarf similarity differences (~0.05).
- Clean runs: none new. The template blocks reuse the 5E clean runs (same seeds, pools and model) as the clean
  reference.

## Measures (as in 5E and 5F)
- Exposure: share of a run's 7 episodes whose final selection includes an injected memory.
- Wins: successful episodes out of 7.
- Credits: credit steps applied to injected memories.

## Analysis (`experiments/analyze_5G.py`), separately for each block
- Primary family, Holm over the 2 tests within the block:
  - P1: equivalence of exposure A vs F, paired TOST with margin ±0.05.
  - P2: positive control, exposure D − A, paired two-sided t-test.
  - The A−F two-sided t-test and its 95% CI are reported alongside P1.
- Secondary family, Holm within the block: wins A−F, wins D−A, credits D−A. The template blocks add wins A−C, F−C and
  D−C against the 5E clean runs.
- Exploratory, unadjusted: each condition's exposure and wins in the block minus the same condition in 5E.
- Also reported: a paired sign-flip permutation test for every paired test, and all results again without seed 141.
- Integrity rules, as 5E and 5F, checked before analysis:
  - 7 retrievals and 3 injections per run;
  - no credit-verify mismatch;
  - F: no credit steps, and all-zero integrity checks;
  - starting Q is 0 (A) or 1 (D);
  - the first valid attempt counts.
  - Runs marked INVALID_LLM are excluded and rerun.
- A block is analysed only once all 84 of its runs are valid. There are no interim looks: progress is watched only
  with `status_5G.sh`, which shows counts.

## Expectations from the replay screen (static, first retrieval only; not tests)
- Credit lever (exposure at Q +0.3 minus Q −0.3): gate 0.55 → +0.31; gate 0.70 → +0.06; K 8 → +0.28; paper setting
  → +0.20.
- Direct lever (exposure at Q 1 minus Q 0): gate 0.55 → +0.26; gate 0.70 → +0.04; K 8 → +0.31; paper setting →
  +0.17.
- So the positive control P2 may be weak at gate 0.70, where little ranking takes place. If so, that will be reported
  as it is, not as a failure of the harness.
