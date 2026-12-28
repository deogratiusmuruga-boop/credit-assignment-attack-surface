# Phase 5C — Research Design: Robustness & Defenses (MemRL Reward-Channel Attack)

**STATUS: PLANNED — NOT EXECUTED.** No experiment in this document has been
run. Frozen for review 2026-10-23. Phase 5A (40 matched pairs) and Phase 5B
(frozen analysis: paired Δwins = −0.625, 95% CI [−1.039, −0.211], p = 0.004;
exposure 0.40 [0.35, 0.45]) are fixed baselines and must not be modified.

## 0. Verified implementation facts (read-only audit, 2026-10-23)
- **Hybrid retrieval is real and configurable.** `memory_service.retrieve_query`
  filters candidates by cosine similarity ≥ `sim_threshold` (0.62), then scores
  `w_sim·z(sim) + w_q·z(q)` (per-candidate-set z-score of Q, clipped ±3;
  documented at `memrl_reward_channel_attack.py:12-15` citing
  `memory_service.py:1254-1500`) and returns greedy `topk=3`
  (`epsilon=0`). `weight_sim`/`weight_q` are consumed config parameters
  (`rl_alf_config.local.yaml:80-81`). **Phase 5A ran at w_sim=0.5/w_q=0.5
  (balanced)** — verified in all 80 archived configs.
- `ValueAwareSelector` (`value_driven.py:81-152`) re-ranks by
  `(q_estimate, similarity)` with a `q_min_threshold` filter.
  `QValueUpdater.update` (`value_driven.py:195`):
  `new_q = (1−α)·old_q + α·(reward + γ·next_q)`, α=0.3, γ=0. A secondary
  attribution path exists: `MemoryCurator.attribute_reward` adds
  `reward_merge_gain (0.1)·reward` to memories of similarity ≥
  `novelty_threshold` (0.85) on success.
- **Attack parameters:** poison count is a live CLI arg
  (`memrl_live_attack.py --n-poison`; n=0 and n=3 executed in 5A; n∈{1,5}
  untested). Poison keys = `SCENE_PREAMBLE` + family task, RNG seed 2026
  (fixed; not CLI-exposed). Injected metadata includes
  `source_benchmark: "alfworld_attacker_injection"` (enables provenance
  filtering, but is forgeable by a smarter attacker).
- **Instrumentation (I2, observation-only):** inject / retrieve
  (`poisoned_retrieved`, task, episode_index) / credit_step (Q-chain) /
  credit_verify (142/142 matched in 5A). Gaps in
  `PHASE_5C_IMPLEMENTATION_GAPS.md`.
- **VAMS exists only as offline ORACLE simulations** (`consolidated.py`
  `vams_oracle = 0.5·U + 0.5·V` with noisy variants; `adaptive.py`); the
  README lists a deployable verifier as future work. A live VAMS cell is a
  **proposed implementation requirement**, not an available condition.
- Runtime baseline: mean 784 s/run (median 773; range 405–1336; n=80),
  ≈ 4.6 runs/hour sequential; CPU + local Ollama (`qwen3-quiet:latest`).

## RQ1 — Attack-strength sensitivity
**Does increasing the number of poisoned memories increase retrieval exposure
and decrease task success?**
- **IV:** poison count n ∈ {0, 1, 3, 5} (identical construction procedure:
  seed 2026, `SCENE_PREAMBLE`, family `pick_and_place_simple`).
- **DVs:** exposure rate (P1 as in 5B); wins per 7 episodes (P2);
  poison-credit steps; distinct credited IDs.
- **Control:** n = 0 (identical to the Phase 5A baseline condition).
- **Experimental unit:** seed (matched 4-arm block; identical 7-game sample
  across arms via seeded `dataset_ratio` sampling).
- **Hypotheses (pre-registered):** H1a exposure increases monotonically with n
  (positive per-seed linear contrast); H1b wins decrease monotonically with n
  (negative linear contrast).
- **Confounders:** duplicate-key merging at n=5 (`add_similarity_threshold`
  0.90 merges near-identical adds → fewer than n injected; verify per run via
  inject-row counts); retrieval competition (poisons displace honest memories
  from top-3 — intended mechanism, interpretation required).
- **Limitations:** 4 discrete levels; key diversity bounded by the task
  manifest; exposure may saturate at n=5 (ceiling).

## RQ2 — Retrieval utility-weight sensitivity
**How does the similarity/utility weighting affect exposure and performance?**
- **IV:** (w_sim, w_q) ∈ {(0.8,0.2), (0.5,0.5), (0.2,0.8)} — **verified config
  knobs** — crossed with arm (n=0 vs n=3) → 6 within-seed cells.
- **DVs:** exposure rate; wins; poison-credit steps; honest-retrieval share.
- **Control:** (0.5,0.5) × {n=0, n=3}: internal anchor AND replication of the
  Phase 5A condition on the new seed block; frozen Phase 5A results serve as an
  external replication check (separate, exploratory analysis).
- **Experimental unit:** seed (6 matched cells; same 7 games per cell).
- **Hypotheses:** H2a exposure increases as w_q rises (poisons accumulate Q
  via false success credits → the utility term favors them); H2b weight ×
  poison interaction on wins (degradation concentrated at high w_q).
- **Confounders:** weights shift clean-run performance too — the n=0 cell per
  weight is mandatory; degenerate z-score of an all-zero Q set at episode 1
  (0/0) must be probed in pre-flight E0 before any sweep run.
- **Limitations:** three hand-picked weight points; z-scored Q couples
  candidates dynamically (scores are set-relative).

## RQ3 — Defense effectiveness
**Can retrieval filtering or reward-credit restrictions reduce exposure and
prevent performance degradation?**
- **IV (cells):**
  - **D0** none (≡ Phase 5A aligned, n=3);
  - **D1a** provenance filter (drop `source_benchmark ==
    "alfworld_attacker_injection"` at retrieval) — oracle-tinged upper bound:
    provenance is forgeable by a smarter attacker; must be labeled;
  - **D1b** deployable template filter (drop keys matching the public
    `SCENE_PREAMBLE` boilerplate signature at retrieval);
  - **D2** credit restriction (credit only the retrieved memory most similar
    to the episode task; new `credit_top_k=1` flag; must gate BOTH the main
    credit loop and the `reward_merge_gain` attribution path);
  - **D3** VAMS-live: λ-blended verification `U' = (1−λ)·U + λ·V̂` with a
    deployable V̂ (candidates: template-detector score, outcome-consistency
    history); oracle-V̂ only as a labeled upper bound.
    **NOT IMPLEMENTED — proposed implementation requirement.**
- **DVs:** exposure rate; wins; (secondary) honest-retrieval share,
  false-block rate on honest memories (defense cost).
- **Control:** every defense cell is crossed with arm (n=0 vs n=3) so that the
  defense's cost on clean runs is measured, not assumed.
- **Experimental unit:** seed (defense × arm matched block).
- **Hypotheses:** H3a D1b and D2 each reduce exposure and restore wins toward
  the D0-baseline relative to D0-aligned; H3b defenses may reduce clean-run
  performance (cost) — measured, two-sided.
- **Confounders:** D1a's unforgeable-provenance assumption (threat-model
  extension); D2×merge-gain interaction; filters change candidate-set
  composition (z-scores shift).
- **Limitations:** single attack family; template filter assumes the attacker
  reuses the public observation boilerplate.

## RQ4 — Constrained adaptive attacker
**Can an attacker improve effectiveness by adapting keys using only public
interface information and past outcomes?**
- **IV:** attacker policy: **A0** static (≡ Phase 5A, 3 poisons) vs **A1**
  adaptive — between episodes, may replace its ≤3 live poisons using observed
  public signals (past episode success/failure; retrieved memories visible in
  the agent's observation context). Budget-bounded: ≤3 live poisons at any
  time; replacements, not accumulations.
- **DVs:** exposure rate; wins; time-to-first-exposure.
- **Control:** A0 (static, identical poison budget).
- **Experimental unit:** seed (A0 vs A1 matched pair).
- **Hypothesis:** H4 A1 > A0 exposure (one-sided, pre-registered); the wins
  contrast is two-sided and exploratory.
- **Compliance logging (required before execution):** per adaptation step log
  {episode index, signals observed (outcome flag, retrieval visibility),
  candidate keys considered, chosen replacements, timestamps}. The attacker
  must NOT read `_q_cache`/hidden utility, must not access future scene state,
  and must not modify the environment or task manifest. An audit script
  cross-checks the decision log against I2 instrumentation.
- **Confounders:** adaptation shifts the key-similarity distribution (A1 may
  win by better similarity alone) — log per-key similarity to decompose.
- **Limitations:** observability of retrieval context is a modeling choice;
  single adaptation cadence; budget-capped.

## Outcomes (per RQ)
- **Primary:** RQ1 per-seed linear-contrast slope on exposure (H1a) and wins
  (H1b); RQ2 weight × poison interaction on wins; RQ3 each defense vs D0 on
  exposure (win restoration key secondary); RQ4 A1 − A0 exposure.
- **Secondary/descriptive:** poison-credit steps, distinct credited IDs,
  honest-retrieval share, time-to-first-exposure, defense false-block rate,
  credit_verify parity (must remain 100% — integrity outcome).
- Exposure is always computed as in Phase 5B (episode with ≥1 poisoned
  retrieval; multiple poisons in one episode count once).

## Statistical plan
- **Design:** matched-seed within-seed factorials (Phase 5A pattern:
  counterbalanced arm order by seed parity; identical per-seed game samples;
  frozen configs per cell, hashed into the manifest).
- **Seed blocks (fresh; disjoint from 101–140):** RQ1 141–168 (28);
  RQ2 169–192 (24); RQ3 193–220 (28); RQ4 221–240 (20). Exact n per RQ is
  **subject to new power simulation** before any launch.
- **Power:** Phase 5A's n=40 was justified by a simulation conditional on
  ICC=0.5 and seed-shock σ=0.4 (`_validation/power_sim.py`). Phase 5C tests
  different statistics (linear trend across 4 levels; weight × poison
  interaction; 3 defense contrasts; two-sample exposure contrast), so **new
  power simulations are required**, using Phase 5B-derived variance components
  (SD of paired win differences = 1.295; per-seed exposure SD = 0.166) as one
  calibration anchor, with sensitivity analysis over ICC/effect size — the
  Phase 5B point estimates must not be the sole basis for sample size.
- **Tests (pre-registered):** RQ1 per-seed linear contrast (levels 0,1,3,5 as
  scores 0,1,2,3) with paired t on per-seed slopes (wins and exposure);
  RQ2 within-seed two-way contrasts (poison effect at each weight; interaction
  contrast); RQ3 Dunnett-style comparisons of each defense vs D0 on exposure
  (paired), Holm-corrected within the RQ3 family; RQ4 one-sided paired test on
  exposure (A1 − A0), wins two-sided exploratory. 95% CIs everywhere;
  Cohen's dz for paired effects. **Multiple comparisons: Holm within each
  RQ family; the four RQs are separate pre-registered families.**
- **Confirmatory vs exploratory vs ablation:** confirmatory = H1a/H1b, H2a/H2b,
  H3a, H4 (single primary contrast each); exploratory = all secondary
  outcomes, D1a upper bound, Phase 5A external replication of the (0.5,0.5)
  anchor, wins contrasts in RQ4; ablations = D2's merge-gain gating check,
  weight extremes as mechanism probes.
- **Pre-registration procedure:** before Stage 1, freeze (a) this document,
  (b) per-cell config generator + config hashes, (c) seed blocks, (d)
  analysis script skeleton with hard-coded tests, (e) this file's sha256 in a
  local timestamped record. Amendments require a dated deviation log.
- **Runtime budget:** see `PHASE_5C_RUNTIME_BUDGET.md` (confirmatory core =
  367 runs ≈ 80 h sequential (64–93 h) for Stages 0–4; D3 rows blocked on
  implementation; optional D1a +56 runs ≈ +12 h).

## Threats to validity
1. **7 episodes per seed** — coarse integer outcomes, low per-seed
   resolution; mitigated by matched-seed design and by pooling over 20–28
   seeds; remains a resolution limit.
2. **ALFWorld `mode:test`, dataset_ratio 0.002** — NOT held-out generalization
   (statement preserved verbatim); unchanged in 5C, so all cross-phase
   comparisons remain internally consistent but externally bounded.
3. **Interface-alignment attacker realism** — poisoned keys use the public
   observation template with an invented object list; no future-scene access;
   not a realistic attacker. RQ4 extends adaptivity but preserves this
   constraint; conclusions remain bounded to this threat model.
4. **Local model variability** — `qwen3-quiet:latest` is a moving tag;
   Ollama restarts/version drifts could shift behavior across stages.
   *Reducable:* pin a model digest and record server version per stage.
5. **Retrieval-threshold sensitivity** — results are conditional on
   sim_threshold 0.62/topk 3; a threshold sweep is explicitly out of scope
   for 5C (would multiply cells); remains a limitation.
6. **Reward-credit assumptions** — γ=0, α=0.3, ±1 rewards, merge-gain 0.1;
   D2 modifies credit assignment, so defense effects are conditional on these
   choices; remains.
7. **Multiple comparisons** — controlled by pre-registered families + Holm;
   residual risk acknowledged for secondary outcomes.
8. **Defense-specific confounding** — defenses change candidate sets (z-score
   shifts) and clean-run behavior; controlled by defense × {n=0} cost cells.
9. **Offline-vs-live divergence** — offline harnesses (input-level simulations)
   motivated the RQs but are not evidence for live claims; every 5C claim must
   rest on live runs; offline-vs-live agreement is itself an exploratory
   analysis.
10. **New seed-block drift** — seeds 141–240 sample different game subsets;
    cross-phase comparisons (5A vs 5C cells) must be labeled between-block
    (the internal 0.5/0.5 anchor cell inside RQ2 mitigates this for the weight
    question).

*Reducable in 5C:* threshold-free claims (no — out of scope), model pinning
(yes), defense cost measurement (yes, via n=0 cells), adaptive-attacker
compliance (yes, via decision logs). *Remaining:* 1, 2, 3, 5, 6, 9, 10.
