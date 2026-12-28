# Experiment 5F (second model: Llama 3.1 8B): analysis-plan addendum

Addendum to `results_5E_warm/ANALYSIS_PLAN_5E.md` for Reviewer 1, comment 3.
Everything not stated here is as in that plan. Written before launch; the time
and SHA-256 values are in `PLAN_TIMESTAMP.txt`. Later changes go under
"Deviations". This is a local time-stamped record, not a public preregistration.

## Known before this addendum was written
- The 5E results with qwen3-quiet: exposure 0.117 normal vs 0.122 frozen (no
  credit effect, equivalence shown); direct Q = 1 raised exposure to 0.240;
  wins 4.79 clean vs 4.50 normal (raw p = 0.03, not significant after Holm).
- Llama smoke test on seed 141 (`results_5F_llama31_test/`, not analysed): both
  runs valid; 21-30% of actions invalid (Qwen on the same seed: 26%); wins
  1-2 of 7; about 3 minutes per run.

## Design
- Model `llama3.1:8b` (Ollama digest 46e0c10c039e), temperature 0; the sweep
  waits if that exact model is not available and stops on failed LLM calls.
- Same 28 seeds (141-168), same warm-start pools (`results_5E_warm/pools`),
  same task sets, injection template and retrieval settings as 5E.
- Conditions: C clean, A normal attack, F frozen Q, D direct Q = 1 (112 runs).
  Similarity-only is left out to keep the run short.

## Tests (two-sided paired t-tests over 28 seeds, alpha 0.05, 95% CI, dz,
## sign-flip permutation as sensitivity)
Primary family (Holm over 3):
- H1 exposure, A minus F (reward credit). Plus TOST equivalence, margin 0.05.
- H2 exposure, D minus A (positive control).
- H3 wins, A minus C (attack effect on task success).
Secondary family (Holm over 3): wins F minus C; wins D minus C; credit steps
per run, D minus A.
Exploratory, no adjustment: Llama minus Qwen for exposure and wins in C, A
and D, paired by seed (same pools and tasks).
Descriptive: injected memory as candidate and selected, ranking choices,
invalid-action rate per condition.

Reading H1 is as in the 5E plan: "no meaningful credit effect" only if the
TOST passes and H2 is significant and positive. Results are also reported
without seed 141. Lower win rates with Llama mean fewer positive rewards, so
credit can push injected Q down more often than up; this is reported, not
corrected for.

## Analysis code
`experiments/analyze_5F.py --tag llama31`

## Deviations
None at launch.
