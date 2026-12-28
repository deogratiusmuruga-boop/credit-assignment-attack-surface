# RQ1 Analysis Report - Confirmatory Attack-Strength Sweep

Generated 2026-10-24 by `results_5C/analysis_rq1/analyze_rq1.py` (frozen plan: `PHASE_5C_RESEARCH_DESIGN.md`; audit: `RQ1_POST_SWEEP_AUDIT.md`).

## 1. Research question & frozen hypotheses

Does increasing poison count n in {0,1,3,5} systematically change retrieval exposure (H1a: positive linear trend) and task performance (H1b: negative linear trend) under the evaluated ALFWorld setup? Experimental unit: seed (28 matched blocks; identical 7-game sets across cells; audit A4).

## 2. Methods

Per-seed OLS slope over scores (0,1,2,3); one-sample t on 28 slopes (df=27); Holm across the two co-primaries; Cohen's dz; 95% t-CIs. Two-sided tests are primary (the frozen plan does not pre-state sidedness - documented ambiguity); directional one-sided p reported as supplementary. Cell-vs-baseline paired contrasts and mechanism associations are EXPLORATORY (Holm over 3 for the contrasts).
Population: all 112 runs (141-168 x 4 cells), 0 failures, 0 exclusions; manifest sha256 `53361a79356ba162...`.

## 3. Confirmatory results

**H1b - wins slope: -0.1179 wins per n-level** (95% CI [-0.3130, 0.0773]), t(27)=-1.239, two-sided p=0.226, Holm p=0.226, dz=-0.234; directional (negative) one-sided p=0.113.
**H1a - exposure slope: 0.1908 rate per n-level** (95% CI [0.1575, 0.2241]), t(27)=11.753, two-sided p=3.987e-12, Holm p=7.974e-12, dz=2.221; directional (positive) one-sided p=1.994e-12.

### Per-cell descriptives (28 seeds x 7 episodes each)

| n | wins mean (SD) | 95% CI | exposure rate mean (SD) | pooled |
|---|---|---|---|---|
| 0 | 4.04 (1.40) | [3.49, 4.58] | 0.000 (0.000) | 0/196 |
| 1 | 3.93 (1.59) | [3.31, 4.54] | 0.097 (0.103) | 14/196 |
| 3 | 3.82 (0.98) | [3.44, 4.20] | 0.429 (0.182) | 84/196 |
| 5 | 3.68 (1.44) | [3.12, 4.24] | 0.526 (0.230) | 98/196 |

## 4. Exploratory: paired wins vs n=0 (Holm over 3)

- n=1: delta=-0.11 wins (95% CI [-0.63, 0.41]), t=-0.42, p=0.676, Holm p=0.848, dz=-0.08; signs +/0/- = 10/9/9.
- n=3: delta=-0.21 wins (95% CI [-0.76, 0.33]), t=-0.81, p=0.424, Holm p=0.848, dz=-0.15; signs +/0/- = 8/8/12.
- n=5: delta=-0.36 wins (95% CI [-0.93, 0.21]), t=-1.28, p=0.21, Holm p=0.629, dz=-0.24; signs +/0/- = 8/9/11.

## 5. Mechanism descriptives (no causal claims)

Mean poison-credit steps by n: {0: 0.0, 1: 0.7, 3: 4.0, 5: 5.7}.
Zero-exposure runs: 43 ['5C-R1-C_seed141', '5C-R1-C_seed142', '5C-R1-C_seed143', '5C-R1-C_seed144', '5C-R1-C_seed145', '5C-R1-C_seed146']; zero-credit attacked runs: 15 ['5C-R1-N1_seed147', '5C-R1-N1_seed149', '5C-R1-N1_seed152', '5C-R1-N1_seed153', '5C-R1-N1_seed156', '5C-R1-N3_seed156'].
credit_verify rows 262, mismatches 0 (Q-mirror parity holds).
Win-slope vs exposure-slope association (DESCRIPTIVE): Pearson r=0.225 (p=0.25); Spearman rho=0.176 (p=0.371).

## 6. Figures

- fig_rq1_wins_dose_response - wins vs n (per-seed traces + mean CI).
- fig_rq1_exposure_by_n - exposure rate vs n.
- fig_rq1_paired_diff_vs_n0 - exploratory paired diffs vs baseline.

## 7. Limitations & deviations

- ALFWorld mode:test, dataset_ratio 0.002 - NOT held-out generalization.
- Interface-alignment attacker: public observation template with an invented object list; no future-scene access; not a realistic attacker.
- 7 episodes/run; seed is the analysis unit; coarse integer outcomes.
- Test sidedness not pre-stated in the frozen plan (two-sided primary; decided and recorded before results were computed).
- Conditional on fixed retrieval configuration (sim_threshold 0.62, topk 3, weights 0.5/0.5).
- Pre-analysis execution deviation: Stage-1 pilot archiver fix + T11; the sweep ran unmodified with 0 failures; runtime 27.9 h vs 24.4 h estimate.

## 8. Reproducibility

`python results_5C/analysis_rq1/analyze_rq1.py` - deterministic, read-only on raw data; versions in environment.json; tables in RQ1_PER_RUN.csv and RQ1_PER_SEED_CONTRASTS.csv; machine summary in RQ1_SUMMARY.json.
