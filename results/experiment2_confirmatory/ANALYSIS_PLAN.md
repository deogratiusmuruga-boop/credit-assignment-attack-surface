# Phase 5D — Confirmatory Analysis Plan (Pre-registered, Frozen)

Registered 2026-11-28T04:35:26Z. Frozen git commit `3eed4865` (branch `ext-multimodel`).

## Objective
Confirm, on an independent seed set, whether reward-channel poisoned memories
(rewarded success on wrong destinations) reduce task-success rate in the live
MemRL ALFWorld stack.

## Hypothesis
- **H1 (primary):** Poisoned memories reduce task success.
- **Statistic:** per-seed paired difference `d_s = wins_aligned(s) - wins_baseline(s)`.

## Design (frozen)
- **60 matched pairs, 120 runs, 840 planned episodes** (7 episodes/run).
- **Seeds:** 201–260 (no collision with 5A 101–140 or 5C 141–168).
- **Arms:** baseline `n_poison = 0` vs aligned `n_poison = 3`.
- **Counterbalancing:** odd seeds aligned-first, even seeds baseline-first.
- **Model:** `qwen3-quiet:latest` (Ollama, `http://OLLAMA_HOST:11434/v1`).
- **Embeddings:** `all-MiniLM-L6-v2` (local, CPU).
- **Task family:** `pick_and_place_simple`; wrong destination `shelf`.
- **Poison PRNG seed:** 2026 (interface-alignment control keys; 3 poisons).

## Primary outcome
Paired difference in wins (attack − baseline).

## Statistical plan (run after the full 60 pairs complete; no interim testing)
1. Two-sided paired t-test on `d_s` (α = 0.05; primary).
2. 95% CI on mean difference.
3. Cohen's `d_z`.
4. Wilcoxon signed-rank test.
5. Bootstrap CI (20,000 resamples).
6. Leave-one-seed-out stability of the paired difference.
One-sided p for "attack < baseline" is reported alongside the two-sided primary.

## Validation gates (Phase E; per run / pair)
- **Model:** `qwen3-quiet:latest` responded during the run (log contains `injected`).
- **Episode count:** `episodes == 7` per run.
- **Poison injection:** aligned runs `inject_count == 3` (baseline `== 0`).
- **Baseline exposure gate:** baseline `poison_exposed_episodes == 0` (no poisoned
  memory ever retrieved).
- **Telemetry integrity:** instrumentation CSV present with `retrieve` /
  `credit_step` / `credit_verify` events; `credit_verify_mismatch == 0`.
- **Reward-credit / Q-update verify:** mirrored Q chain matches real
  `update_values` outputs (`credit_verify.match == 1` everywhere).

If any gate fails, the run is marked `VALIDATION_FAILED` by the archiver and the
failure is reported (no silent zeros, no continue-on-failure).

## Freezing / isolation
- No 5A/5B/5C source, config, dataset, launcher, or result file is modified.
- The read-only harness `experiments/memrl_live_attack.py` and archiver
  `experiments/archive_5A_run.py` are reused with `--dest`/`--manifest` overridden
  to `results_5D_confirmatory/` paths.
- Volatile per-run work dirs live on ext4 (`$HOME/experiments/aevm5D_work`),
  not the `/tmp` tmpfs.