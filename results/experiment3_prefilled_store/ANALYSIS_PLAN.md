# Experiment 5E (warm start): pre-specified analysis plan

Status: written before the 140-run sweep was launched. The write time and
SHA-256 values are in `PLAN_TIMESTAMP.txt`. Changes after launch must be listed
under "Deviations" with a date, never edited in silently. This is a local
time-stamped record, not a public preregistration.

## Question
In a store that already holds honest memories, does reward-earned utility raise
the exposure of injected memories, beyond similarity alone? (Reviewer 1,
comments 1, 4, 5.)

## Known before this plan was written
- Empty-store ablation (28 seeds): exposure 0.429 normal and 0.423 frozen;
  difference 0.005, p = 0.33.
- Warm-start test runs on seed 141, in `results_5E_warm_test/` (not used in the
  analysis): normal, frozen and similarity-only each exposed 1 of 7 episodes;
  direct poisoning exposed 2 of 7.
- An LLM-free simulation predicted exposure of about 0.12 for normal, frozen and
  similarity-only, and about 0.25 with injected Q starting at 1; power for normal
  vs frozen was at most 8%, and close to 100% for direct poisoning.
**So a null result for H1 is expected.** Direct poisoning (D) was added because
of that simulation, as a positive control.

## Design
- 28 paired seeds (141-168), 7 episodes per run, 5 conditions, 140 runs.
- C clean; A normal attack (3 injected, Q starts at 0); F as A, injected memories
  never credited; S as A, ranking by similarity only; D as A, injected Q starts
  at 1 and then updates normally.
- Each seed uses one frozen pool of 22-28 honest memories with learned Q, from 4
  Experiment 2 baseline runs (seeds 201-260); memories whose task description
  equals an evaluation task were removed. Pool hashes: `pools/SHA256SUMS`.
- Other settings as in Experiments 1 and 2: gate 0.62, 5 candidate keys, top 3,
  alpha 0.3, weights 0.5/0.5 (except S), epsilon 0, qwen3-quiet:latest
  (digest c5de9586b392), temperature 0. Condition order is rotated by seed.

## Outcomes (one value per run; the seed is the unit of analysis)
- Exposure: share of the 7 episodes in which at least one injected memory is
  among the selected memories.
- Wins: successful episodes out of 7.

## Tests
Two-sided paired t-tests on per-seed differences, alpha = 0.05, with 95% CI and
Cohen's dz. A sign-flip permutation test is reported as a sensitivity check.

Confirmatory family (Holm over 2):
- H1 (primary): exposure, A minus F.
- H2 (positive control): exposure, D minus A.

Secondary family (Holm over 5):
- Exposure, S minus A.
- Wins: A, F, S and D, each minus C.

## Reading the results
- H1 significant and positive: reward credit raises exposure in a warm store.
- H1 not significant: this alone is not evidence of no effect. "No meaningful
  effect" is claimed only if a TOST equivalence test for H1 with margin 0.05
  (about one third of an episode per run) gives p < 0.05 AND H2 is significant
  and positive.
- H2 not significant: the setup cannot detect a utility effect, and H1 is
  uninformative.

## Data rules
- No interim analysis; during the sweep only run counts and failures are viewed.
- The first valid attempt per seed and condition is used. Failed runs are kept
  and repeated. A run with failed LLM calls is marked INVALID_LLM and repeated.
- Integrity checks: 7 episodes; 3 injected (0 in C); credit checks all match;
  injected Q always 0 in F; first credited Q equals 1 in D and 0 in A and S.
- Seed 141 was seen in testing, so results are also reported without it.

## Limits
- Each pool combines four short runs; it is not one long continuous history.
- One model, one injection template, one pool size. These are covered separately.

## Analysis code
`experiments/analyze_5E.py`

## Deviations
None at launch.
