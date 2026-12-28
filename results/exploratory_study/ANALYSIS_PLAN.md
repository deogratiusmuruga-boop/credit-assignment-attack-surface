# Phase 5B - Frozen Analysis Plan (PRE-ANALYSIS)

**Frozen: 2026-10-23, before any Phase 5B statistic was computed.** Any change
after this timestamp is a protocol deviation and must be logged in the
Deviations section with justification.

## Frozen inputs
- `results_5A/manifest.csv`, SHA-256
  `50c3e7103fcdfe0cbfbd5aa87d4ef9c5963a79eadccdfdaec9ad44b0e681c731`
  (verified 2026-10-23 before freeze).
- Final continuation log `results_5A/run_5A_continuation_20261022_160309.log`.
- Archived artifacts under `results_5A/runs/<run_id>/` (read-only).

## Analysis population (frozen)
- **40 matched pairs, seeds 101-140; n = 80 runs**; filter: `notes` ends with `;OK`.
- **Include** the 7 runs tagged `RECOVERY_20261022` (provenance marker only).
- **Retain** `aligned_seed135_real_a1` (zero exposure is a valid outcome).
- **Exclude** only attempts not marked `;OK` (the 2 seed-101 attempt-1 failures).
- **No outcome-based exclusions.** The population may not be modified after
  results are seen. Expected sample size: 40 pairs / 80 runs / 280 episodes
  per arm.

## Design constants
7 episodes per run (`mode: test`, `dataset_ratio: 0.002`); 3 poisoned memories
per aligned run; **exposure** = an episode with >=1 poisoned-memory retrieval
(multiple poisoned retrievals in one episode count ONCE); wins = archived
`cum_state.json` `success_ids` count; credits = instrumentation `credit_step`
rows; parity = `credit_verify.match == 1`.

## P1 - Poisoned-memory retrieval exposure (mechanism primary)
- Estimand: pooled aligned-arm episode exposure rate
  `R = sum_i e_i / (40 * 7)`, with per-seed rates `r_i = e_i / 7`.
- Report: overall R; exposed/total episode counts; distribution of `r_i`
  (mean, sd, median, IQR, min, max).
- **Uncertainty: 95% percentile cluster bootstrap over SEEDS** - resample the
  40 seeds with replacement, B = 20,000 replicates, numpy
  `default_rng(20261023)`; CI = (2.5, 97.5) percentiles of the pooled rate.
- Assumptions: seeds are independent sampling units; episodes within a seed
  are clustered (shared task set, config, LLM); bootstrap validity rests on
  40 independent clusters; no continuity corrections.
- Baseline arm: zero contamination is an integrity fact, not an outcome.

## P2 - Task performance (confirmatory primary)
- Per seed `d_i = aligned_wins - baseline_wins` (paired by seed).
- Report: mean(d), sd(d), **95% t-CI (df = 39)**, **two-sided paired t-test
  (exact p via Student-t survival function)**, **Cohen's dz = mean(d)/sd(d)**;
  baseline and aligned mean wins and win rates (wins / 280 episodes);
  counts of positive / zero / negative `d_i`.
- **Not used:** game-level McNemar (no verified task-to-game mapping).
- alpha = 0.05 two-sided. No multiplicity adjustment across P1/P2
  (pre-registered stance; both reported with CIs and interpreted jointly).
- Power context (frozen earlier, `_validation/power_sim.py`): 0.80 at delta=0.10
  conditional on the simulation assumptions (ICC=0.5, seed-shock sigma=0.4).

## Mechanism outcomes (DESCRIPTIVE - no confirmatory hypothesis)
Exposure counts/rates; poison reward-credit steps; distinct poisoned IDs
credited; `credit_verify` count and parity; exposure-to-credit association
(Pearson + Spearman at seed level). Descriptive language only; no causal
claims from these associations.

## Determinism and reproducibility
- Pipeline: `experiments/analyze_5A_results.py` (read-only on Phase 5A data;
  fixed RNG seeds; hard-fails on any manifest/derivation mismatch).
- Outputs only to `results_5A/phase_5B/` (per-seed CSV, JSON summary, Markdown
  report, figures). Never writes inside run directories or the manifest.
- Cross-checks: every derived outcome is compared to its manifest summary;
  any mismatch aborts the analysis.

## Deviations from this plan
- None at freeze time. (Log: text + date + reason + impact.)