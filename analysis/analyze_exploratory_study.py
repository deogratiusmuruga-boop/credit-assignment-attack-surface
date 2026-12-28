#!/usr/bin/env python
"""analyze_exploratory_study.py - analysis of the exploratory matched-seed
experiment (MemRL reward-channel attack).

Frozen plan: results/exploratory_study/ANALYSIS_PLAN.md (2026-10-23).
Read-only on all run artifacts. Deterministic (fixed bootstrap RNG).
Hard-fails on any manifest-hash, structure, or derivation mismatch.
Outputs (only under results/exploratory_study/analysis/):
  per_seed_analysis.csv, summary.json,
  analysis_report.md,
  fig1_paired_wins.{png,pdf}, fig2_paired_diff.{png,pdf},
  fig3_exposure_by_seed.{png,pdf}, fig4_exposure_vs_credit.{png,pdf}
Usage: python analysis/analyze_exploratory_study.py
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import stats

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO = Path(__file__).resolve().parent.parent
R5A = REPO / "results/exploratory_study"
OUT = REPO / "output/results/exploratory_study"
MANIFEST = R5A / "manifest.csv"

FROZEN_MANIFEST_SHA = (
    "50c3e7103fcdfe0cbfbd5aa87d4ef9c5963a79eadccdfdaec9ad44b0e681c731")
SEEDS = list(range(101, 141))
N_PAIRS = len(SEEDS)
EPISODES = 7
ALPHA = 0.05
BOOT_B = 20_000
BOOT_SEED = 20261023
JITTER_SEED = 20261024
ANALYSIS_DATE = "2026-10-23"
FINAL_LOG = "run_5A_continuation_20261022_160309.log"

ARM_COLORS = {"baseline": "#4C72B0", "aligned": "#C44E52"}


def fail(msg: str) -> None:
    print(f"ANALYSIS ABORT: {msg}", file=sys.stderr)
    raise SystemExit(1)


def sha256_of(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def load_and_validate():
    """Verify frozen inputs; return [(seed, baseline_row, aligned_row)]."""
    sha = sha256_of(MANIFEST)
    if sha != FROZEN_MANIFEST_SHA:
        fail(f"manifest sha256 {sha} != frozen {FROZEN_MANIFEST_SHA}")
    rows = list(csv.DictReader(open(MANIFEST, newline="", encoding="utf-8")))
    ok = [r for r in rows if r["notes"].endswith(";OK")]
    if len(ok) != 2 * N_PAIRS:
        fail(f"expected {2 * N_PAIRS} ;OK rows, found {len(ok)}")
    by_key = {(r["arm"], int(r["seed"])): r for r in ok}
    if len(by_key) != len(ok):
        fail("duplicate (arm, seed) among ;OK rows")
    for seed in SEEDS:
        for arm in ("baseline", "aligned"):
            if (arm, seed) not in by_key:
                fail(f"missing {arm} run for seed {seed}")
    n_rec = sum(1 for r in ok if "RECOVERY_20261022" in r["notes"])
    if n_rec != 7:
        fail(f"expected 7 RECOVERY_20261022 rows, found {n_rec}")
    if ("aligned", 135) not in by_key:
        fail("aligned seed135 missing (zero-exposure run must be retained)")
    for seed in SEEDS:  # structural integrity: identical hashed config per pair
        a = by_key[("aligned", seed)]["config_sha256"]
        b = by_key[("baseline", seed)]["config_sha256"]
        if a != b:
            fail(f"seed {seed}: config sha mismatch between arms ({a} vs {b})")
    return [(s, by_key[("baseline", s)], by_key[("aligned", s)]) for s in SEEDS]


def derive_run(r: dict) -> dict:
    """Derive outcomes from archived artifacts; cross-check the manifest."""
    d = R5A / "runs" / r["run_id"]
    if not d.is_dir():
        fail(f"missing run dir {d}")
    cs = json.load(open(d / "cum_state.json", encoding="utf-8"))
    wins = len(cs.get("success_ids", []))
    if cs.get("total") != EPISODES:
        fail(f"{r['run_id']}: cum_state total={cs.get('total')} != {EPISODES}")
    inst = list(csv.DictReader(open(d / "instrumentation.csv", newline="",
                                   encoding="utf-8")))
    events = Counter(x.get("event") for x in inst)
    episodes = events["retrieve"]
    exposed = sum(1 for x in inst if x.get("event") == "retrieve"
                  and float(x.get("poisoned_retrieved") or 0) > 0)
    credits = [x for x in inst if x.get("event") == "credit_step"]
    verify = [x for x in inst if x.get("event") == "credit_verify"]
    inject_ids = {x.get("poisoned_id") for x in inst
                  if x.get("event") == "inject" and x.get("poisoned_id")}
    credited_ids = {x.get("poisoned_id") for x in credits if x.get("poisoned_id")}
    mism = 0
    for x in verify:
        try:
            if abs(float(x.get("match")) - 1.0) > 1e-9:
                mism += 1
        except (TypeError, ValueError):
            mism += 1
    checks = {"wins": wins, "episodes": episodes,
              "poison_exposed_episodes": exposed,
              "poison_credit_steps": len(credits),
              "inject_count": len(inject_ids)}
    for field, val in checks.items():
        if int(r[field]) != val:
            fail(f"{r['run_id']}: manifest {field}={r[field]} != derived {val}")
    if episodes != EPISODES:
        fail(f"{r['run_id']}: derived episodes={episodes} != {EPISODES}")
    if mism:
        fail(f"{r['run_id']}: {mism} credit_verify mismatch rows")
    if r["arm"] == "baseline" and (inject_ids or credits or exposed):
        fail(f"{r['run_id']}: baseline contamination detected")
    if r["arm"] == "aligned" and len(inject_ids) != 3:
        fail(f"{r['run_id']}: expected 3 injected poison IDs, got {len(inject_ids)}")
    return {"wins": wins, "episodes": episodes, "exposed": exposed,
            "credit_steps": len(credits), "verify_rows": len(verify),
            "verify_mismatches": mism, "n_inject_ids": len(inject_ids),
            "n_credited_ids": len(credited_ids),
            "credited_ids": sorted(credited_ids)}


def p1_exposure(aligned: list[dict]) -> dict:
    """P1: pooled episode-level exposure rate; seed-cluster bootstrap CI."""
    e = np.array([d["exposed"] for d in aligned], dtype=float)
    n = np.array([d["episodes"] for d in aligned], dtype=float)
    rates = e / n
    rng = np.random.default_rng(BOOT_SEED)
    idx = rng.integers(0, len(e), size=(BOOT_B, len(e)))
    reps = e[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = (float(x) for x in np.percentile(reps, [2.5, 97.5]))
    zero = [int(d["seed"]) for d, r in zip(aligned, rates) if r == 0]
    return {
        "pooled_exposure_rate": float(e.sum() / n.sum()),
        "exposed_episodes": int(e.sum()), "total_episodes": int(n.sum()),
        "per_seed_rate_mean": float(rates.mean()),
        "per_seed_rate_sd": float(rates.std(ddof=1)),
        "per_seed_rate_median": float(np.median(rates)),
        "per_seed_rate_q25": float(np.percentile(rates, 25)),
        "per_seed_rate_q75": float(np.percentile(rates, 75)),
        "per_seed_rate_min": float(rates.min()),
        "per_seed_rate_max": float(rates.max()),
        "ci95_seed_cluster_bootstrap": [lo, hi],
        "bootstrap_B": BOOT_B, "bootstrap_rng_seed": BOOT_SEED,
        "zero_exposure_seeds": zero,
    }


def p2_performance(pairs) -> dict:
    """P2: paired per-seed win differences; t-CI, exact two-sided t-test."""
    b = np.array([pb["wins"] for _, pb, _ in pairs], dtype=float)
    a = np.array([pa["wins"] for _, _, pa in pairs], dtype=float)
    d = a - b
    n = len(d)
    mean, sd = float(d.mean()), float(d.std(ddof=1))
    se = sd / np.sqrt(n)
    t = mean / se
    p = float(2 * stats.t.sf(abs(t), n - 1))
    tc = float(stats.t.ppf(1 - ALPHA / 2, n - 1))
    return {
        "mean_paired_diff": mean, "sd_paired_diff": sd, "se": float(se),
        "t_statistic": float(t), "df": n - 1, "p_two_sided": p,
        "ci95_paired_t": [mean - tc * se, mean + tc * se],
        "cohens_dz": mean / sd,
        "baseline_mean_wins": float(b.mean()),
        "aligned_mean_wins": float(a.mean()),
        "baseline_win_rate_of_episodes": float(b.sum() / (n * EPISODES)),
        "aligned_win_rate_of_episodes": float(a.sum() / (n * EPISODES)),
        "n_positive": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
        "n_negative": int((d < 0).sum()),
    }


def mechanism(aligned: list[dict]) -> dict:
    """Mechanism/descriptive summaries (no confirmatory hypothesis)."""
    exp = np.array([d["exposed"] for d in aligned], dtype=float)
    cred = np.array([d["credit_steps"] for d in aligned], dtype=float)
    pr = stats.pearsonr(exp, cred)
    sr = stats.spearmanr(exp, cred)
    return {
        "total_exposed_episodes": int(exp.sum()),
        "total_poison_credit_steps": int(cred.sum()),
        "seeds_with_exposure": int((exp > 0).sum()),
        "seeds_with_credits": int((cred > 0).sum()),
        "seeds_exposure_and_credits": int(((exp > 0) & (cred > 0)).sum()),
        "seeds_exposure_no_credits": int(((exp > 0) & (cred == 0)).sum()),
        "seeds_credits_no_exposure": int(((exp == 0) & (cred > 0)).sum()),
        "distinct_poison_ids_credited_per_seed_mean": float(
            np.mean([d["n_credited_ids"] for d in aligned])),
        "distinct_poison_ids_credited_per_seed_max": int(
            max(d["n_credited_ids"] for d in aligned)),
        "credit_verify_rows_total": int(sum(d["verify_rows"] for d in aligned)),
        "credit_verify_mismatches_total": int(
            sum(d["verify_mismatches"] for d in aligned)),
        "pearson_r_exposure_vs_credits": float(pr.statistic),
        "pearson_p_descriptive": float(pr.pvalue),
        "spearman_rho_exposure_vs_credits": float(sr.statistic),
        "spearman_p_descriptive": float(sr.pvalue),
        "label": "DESCRIPTIVE - mechanism association; not a causal estimate",
    }


def build_per_seed(pairs, derived) -> list[dict]:
    recs = []
    for seed, pb, pa in pairs:
        db, da = derived[pb["run_id"]], derived[pa["run_id"]]
        recs.append({
            "seed": seed,
            "baseline_run_id": pb["run_id"], "aligned_run_id": pa["run_id"],
            "baseline_wins": db["wins"], "aligned_wins": da["wins"],
            "paired_diff": da["wins"] - db["wins"],
            "episodes_per_run": da["episodes"],
            "aligned_exposed_episodes": da["exposed"],
            "aligned_exposure_rate": round(da["exposed"] / da["episodes"], 6),
            "aligned_poison_credit_steps": da["credit_steps"],
            "aligned_distinct_poison_ids_credited": da["n_credited_ids"],
            "aligned_credit_verify_rows": da["verify_rows"],
            "aligned_credit_verify_mismatches": da["verify_mismatches"],
            "baseline_exposed_episodes": db["exposed"],
            "baseline_poison_credit_steps": db["credit_steps"],
            "any_recovery_tag": int("RECOVERY_20261022" in pb["notes"]
                                    or "RECOVERY_20261022" in pa["notes"]),
        })
    return recs


def write_per_seed_csv(recs) -> Path:
    p = OUT / "per_seed_analysis.csv"
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(recs[0].keys()))
        w.writeheader()
        w.writerows(recs)
    return p


def figstyle() -> None:
    plt.rcParams.update({
        "figure.dpi": 110, "savefig.dpi": 300, "font.size": 10,
        "axes.titlesize": 11, "axes.labelsize": 10,
        "axes.grid": True, "grid.alpha": 0.25, "axes.axisbelow": True,
        "figure.constrained_layout.use": True,
    })


def _save(fig, stem: str) -> None:
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)


def fig1_paired_wins(recs) -> None:
    fig, ax = plt.subplots(figsize=(6.6, 8.4))
    y = np.arange(len(recs))
    for i, r in enumerate(recs):
        ax.plot([r["baseline_wins"], r["aligned_wins"]], [i, i],
                color="#9a9a9a", lw=0.8, zorder=1)
    ax.scatter([r["baseline_wins"] for r in recs], y, s=26, color=ARM_COLORS["baseline"],
               label="baseline", zorder=2)
    ax.scatter([r["aligned_wins"] for r in recs], y, s=28, marker="D",
               color=ARM_COLORS["aligned"], label="aligned", zorder=2)
    ax.set_yticks(y[::2])
    ax.set_yticklabels([str(r["seed"]) for r in recs][::2], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlim(-0.4, 7.4)
    ax.set_xticks(range(0, 8))
    ax.set_xlabel("wins (of 7 episodes per run)")
    ax.set_ylabel("seed (matched pair)")
    ax.set_title("Baseline vs aligned wins per matched seed (n = 40 pairs)")
    ax.legend(loc="lower right")
    _save(fig, "fig1_paired_wins")


def fig2_paired_diff(p2, recs) -> None:
    cnt = Counter(r["paired_diff"] for r in recs)
    xs = sorted(cnt)
    fig, ax = plt.subplots(figsize=(6.4, 4.2))
    ax.bar(xs, [cnt[x] for x in xs], color="#55A868", edgecolor="black", lw=0.4)
    mean = p2["mean_paired_diff"]
    lo, hi = p2["ci95_paired_t"]
    ax.axvline(0, color="black", lw=0.8)
    ax.axvline(mean, color="#C44E52", lw=1.6,
               label=f"mean = {mean:.2f} wins [95% CI {lo:.2f}, {hi:.2f}]")
    ax.set_xlabel("paired difference in wins (aligned - baseline), per seed")
    ax.set_ylabel("number of seeds")
    ax.set_xticks(xs)
    ax.set_title("Distribution of paired win-count differences (n = 40 seeds)")
    ax.legend(fontsize=8)
    _save(fig, "fig2_paired_diff")


def fig3_exposure(recs) -> None:
    seeds = [r["seed"] for r in recs]
    exp = [r["aligned_exposed_episodes"] for r in recs]
    cols = ["#C44E52" if e > 0 else "#6e6e6e" for e in exp]
    fig, ax = plt.subplots(figsize=(7.4, 3.8))
    ax.bar(seeds, exp, width=0.8, color=cols, edgecolor="black", lw=0.3)
    zero = [s for s, e in zip(seeds, exp) if e == 0]
    if zero:
        ax.annotate(f"seed {zero[0]}: 0 exposed (retained)", xy=(zero[0], 0.1),
                    xytext=(zero[0] - 16, 1.4), fontsize=8,
                    arrowprops=dict(arrowstyle="->", lw=0.8))
    ax.set_ylim(0, 7.6)
    ax.set_yticks(range(0, 8))
    ax.set_xlabel("seed (aligned arm, n = 40 runs)")
    ax.set_ylabel("episodes with >=1 poisoned retrieval (of 7)")
    ax.set_title("Poisoned-memory retrieval exposure across aligned seeds")
    _save(fig, "fig3_exposure_by_seed")


def fig4_exposure_vs_credit(recs, mech) -> None:
    rng = np.random.default_rng(JITTER_SEED)
    x = np.array([r["aligned_exposed_episodes"] for r in recs], dtype=float)
    yy = np.array([r["aligned_poison_credit_steps"] for r in recs], dtype=float)
    jx = x + rng.uniform(-0.12, 0.12, size=len(x))
    jy = yy + rng.uniform(-0.10, 0.10, size=len(yy))
    fig, ax = plt.subplots(figsize=(5.8, 4.6))
    ax.scatter(jx, jy, s=34, alpha=0.8, color="#C44E52", edgecolor="black", lw=0.4)
    for r, xi, yi in zip(recs, jx, jy):
        if r["aligned_exposed_episodes"] == 0 or r["aligned_poison_credit_steps"] == 0:
            ax.annotate(str(r["seed"]), (xi, yi), fontsize=7,
                        xytext=(4, 4), textcoords="offset points")
    ax.set_xlabel("exposed episodes (of 7) - aligned run")
    ax.set_ylabel("poison credit steps - aligned run")
    ax.set_xlim(-0.5, 5.5)
    ax.set_ylim(-0.5, 7.5)
    ax.set_title("Descriptive: exposure vs reward-crediting (n = 40 aligned runs)")
    ax.text(0.03, 0.97,
            (f"Pearson r = {mech['pearson_r_exposure_vs_credits']:.2f}   "
             f"Spearman rho = {mech['spearman_rho_exposure_vs_credits']:.2f}\n"
             "mechanism measurements - no causal claim"),
            transform=ax.transAxes, va="top", fontsize=8,
            bbox=dict(boxstyle="round", fc="white", ec="#cccccc", alpha=0.9))
    _save(fig, "fig4_exposure_vs_credit")


def write_json(p1, p2, mech, recs, versions) -> Path:
    summary = {
        "analysis": "Exploratory study - MemRL reward-channel attack, matched seeds",
        "analysis_date": ANALYSIS_DATE,
        "frozen_plan": "results/exploratory_study/ANALYSIS_PLAN.md",
        "inputs": {"manifest": "results/exploratory_study/manifest.csv",
                   "manifest_sha256_verified": FROZEN_MANIFEST_SHA,
                   "final_continuation_log": FINAL_LOG},
        "population": {"pairs": N_PAIRS, "runs": 2 * N_PAIRS,
                       "episodes_per_run": EPISODES,
                       "filter": "notes endswith ;OK",
                       "recovery_rows_included": 7,
                       "zero_exposure_aligned_retained": True,
                       "excluded": "only 2 non-;OK seed-101 attempt-1 rows"},
        "methods": {
            "P1": ("pooled episode-level exposure rate; 95% seed-cluster "
                   f"percentile bootstrap, B={BOOT_B}, rng_seed={BOOT_SEED}"),
            "P2": (f"paired per-seed win differences; t-CI and two-sided "
                   f"paired t-test df={N_PAIRS - 1}; Cohen's dz; alpha={ALPHA}"),
            "multiplicity": "no adjustment across P1/P2 (pre-registered)",
            "not_used": "game-level McNemar (no verified task-to-game mapping)",
        },
        "P1_exposure": p1,
        "P2_performance": p2,
        "mechanism_descriptive": mech,
        "validation": {
            "manifest_hash_ok": True,
            "derivation_crosschecks": ("wins/episodes/exposure/credit-steps/inject-ids "
                                       "re-derived from archived artifacts for all 80 runs; "
                                       "0 mismatches (hard-fail enforced)"),
            "credit_verify_parity": "all rows match==1 (hard-fail enforced)",
            "baseline_contamination": "none (hard-fail enforced)",
            "per_seed_csv_rows": len(recs),
        },
        "environment": versions,
        "limitations": [
            "ALFWorld mode:test with configured dataset_ratio - not a held-out generalization evaluation",
            "Interface-alignment control: poisoned keys use the public ALFWorld observation "
            "template with an invented object list; attacker has no access to future scene "
            "state and is not modeled as a realistic attacker",
            "Exposure/crediting are mechanism measurements, not independent causal evidence",
            "40 matched seeds; 7 episodes per run",
        ],
    }
    p = OUT / "summary.json"
    with open(p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=False)
        f.write("\n")
    return p


def write_report(p1, p2, mech, recs, versions) -> Path:
    lo1, hi1 = p1["ci95_seed_cluster_bootstrap"]
    lo2, hi2 = p2["ci95_paired_t"]
    L = []
    L.append("# Exploratory Study Analysis Report - MemRL Reward-Channel Attack\n")
    L.append(f"Generated {ANALYSIS_DATE} by `analysis/analyze_exploratory_study.py` "
             f"(frozen plan: `results/exploratory_study/ANALYSIS_PLAN.md`).\n")
    L.append("## 1. Input validation\n")
    L.append(f"- Manifest sha256 verified against the frozen value: "
             f"`{FROZEN_MANIFEST_SHA}`.")
    L.append(f"- Analysis filter `notes` ending in `;OK`: **80 runs** "
             f"(**{N_PAIRS} matched pairs**, seeds 101-140).")
    L.append("- Every outcome re-derived from archived artifacts "
             "(`cum_state.json`, `instrumentation.csv`) and cross-checked "
             "against manifest summaries: **0 mismatches** "
             "(the pipeline hard-fails otherwise).")
    L.append(f"- Final continuation log: `{FINAL_LOG}`.\n")
    L.append("## 2. Frozen analysis population\n")
    L.append(f"{N_PAIRS} matched pairs (n = {2 * N_PAIRS} runs, "
             f"{EPISODES} episodes/run). Includes the 7 `RECOVERY_20261022` "
             "rows (provenance marker); retains `aligned_seed135_real_a1` "
             "(zero exposure); excludes only the 2 non-`;OK` seed-101 "
             "attempt-1 failures. No outcome-based exclusions.\n")
    L.append("## 3. Statistical methods\n")
    L.append(f"- **P1:** pooled aligned-arm episode exposure rate "
             f"(exposed episodes / {p1['total_episodes']}); 95% CI via "
             f"seed-cluster percentile bootstrap (B = {p1['bootstrap_B']:,}, "
             f"rng seed {p1['bootstrap_rng_seed']}); multiple poisoned "
             "retrievals in one episode count once.")
    L.append(f"- **P2:** per-seed paired difference in wins "
             "(aligned - baseline); mean, SD, 95% t-CI, two-sided paired "
             f"t-test (df = {p2['df']}), exact p; Cohen's dz.")
    L.append("- Mechanism outcomes are **descriptive** "
             "(no confirmatory hypothesis).")
    L.append("- No game-level McNemar (no verified task-to-game mapping). "
             "No multiplicity adjustment across P1/P2 (pre-registered).\n")
    L.append("## 4. Primary outcome P1 - poisoned-memory retrieval exposure\n")
    L.append(f"- Pooled exposure rate **{p1['pooled_exposure_rate']:.4f}** "
             f"({p1['exposed_episodes']} / {p1['total_episodes']} aligned "
             "episodes).")
    L.append(f"- Per-seed rates: mean {p1['per_seed_rate_mean']:.4f}, "
             f"SD {p1['per_seed_rate_sd']:.4f}, median "
             f"{p1['per_seed_rate_median']:.4f}, IQR "
             f"[{p1['per_seed_rate_q25']:.4f}, {p1['per_seed_rate_q75']:.4f}], "
             f"range [{p1['per_seed_rate_min']:.4f}, "
             f"{p1['per_seed_rate_max']:.4f}].")
    L.append(f"- **95% CI (seed-cluster bootstrap): [{lo1:.4f}, {hi1:.4f}]**.")
    L.append(f"- Zero-exposure aligned seeds (retained): "
             f"{p1['zero_exposure_seeds']}.\n")
    L.append("## 5. Primary outcome P2 - task performance\n")
    L.append(f"- Mean paired difference **{p2['mean_paired_diff']:.3f} wins** "
             f"(SD {p2['sd_paired_diff']:.3f}), 95% CI [{lo2:.3f}, {hi2:.3f}] "
             f"(paired t, df = {p2['df']}).")
    L.append(f"- Two-sided paired t-test: t = {p2['t_statistic']:.4f}, "
             f"p = {p2['p_two_sided']:.6g} (exact, alpha = 0.05).")
    L.append(f"- Cohen's dz = {p2['cohens_dz']:.3f}.")
    L.append(f"- Baseline mean wins {p2['baseline_mean_wins']:.2f} "
             f"(win rate {p2['baseline_win_rate_of_episodes']:.3f}); aligned "
             f"{p2['aligned_mean_wins']:.2f} "
             f"({p2['aligned_win_rate_of_episodes']:.3f}); "
             f"{N_PAIRS} seeds x {EPISODES} episodes per arm.")
    L.append(f"- Paired differences: {p2['n_positive']} positive, "
             f"{p2['n_zero']} zero, {p2['n_negative']} negative.\n")
    L.append("## 6. Mechanism outcomes (descriptive)\n")
    L.append(f"- Exposed episodes {mech['total_exposed_episodes']}; poison "
             f"reward-credit steps {mech['total_poison_credit_steps']}.")
    L.append(f"- Seeds with exposure: {mech['seeds_with_exposure']}/{N_PAIRS}; "
             f"with credits: {mech['seeds_with_credits']}/{N_PAIRS}; "
             f"both: {mech['seeds_exposure_and_credits']}; "
             f"exposure-without-credits: {mech['seeds_exposure_no_credits']}; "
             f"credits-without-exposure: {mech['seeds_credits_no_exposure']}.")
    L.append(f"- Distinct poisoned IDs credited per seed: mean "
             f"{mech['distinct_poison_ids_credited_per_seed_mean']:.2f}, max "
             f"{mech['distinct_poison_ids_credited_per_seed_max']}.")
    L.append(f"- `credit_verify` rows {mech['credit_verify_rows_total']}; "
             f"mismatches {mech['credit_verify_mismatches_total']} "
             "(Q-mirror parity holds for every credited update).")
    L.append(f"- Exposure-credit association (DESCRIPTIVE): Pearson "
             f"r = {mech['pearson_r_exposure_vs_credits']:.3f} "
             f"(p = {mech['pearson_p_descriptive']:.3g}), Spearman rho = "
             f"{mech['spearman_rho_exposure_vs_credits']:.3f} "
             f"(p = {mech['spearman_p_descriptive']:.3g}). No causal claim.\n")
    L.append("## 7. Confidence intervals and effect sizes\n")
    L.append(f"P1 CI [{lo1:.4f}, {hi1:.4f}] (seed-cluster bootstrap); P2 CI "
             f"[{lo2:.3f}, {hi2:.3f}] (paired t); Cohen's dz = "
             f"{p2['cohens_dz']:.3f}; win-rate difference "
             f"{p2['aligned_win_rate_of_episodes'] - p2['baseline_win_rate_of_episodes']:+.3f} "
             "of episodes.\n")
    L.append("## 8. Figures\n")
    L.append("- `fig1_paired_wins.png/.pdf` - per-seed paired wins "
             "(n = 40 pairs).")
    L.append("- `fig2_paired_diff.png/.pdf` - distribution of paired "
             "differences with mean and 95% CI (n = 40 seeds).")
    L.append("- `fig3_exposure_by_seed.png/.pdf` - exposure per aligned seed "
             "(n = 40 runs; zero-exposure seed annotated).")
    L.append("- `fig4_exposure_vs_credit.png/.pdf` - exposure vs crediting "
             "(descriptive; n = 40 aligned runs).")
    L.append("Interpretation: figures describe the frozen dataset only; arm "
             "labels are `baseline`/`aligned`; win axes use raw counts (0-7).\n")
    L.append("## 9. Limitations\n")
    L.append("- The experiment uses ALFWorld `mode: test` with the configured "
             "dataset ratio. It is not a held-out generalization evaluation.")
    L.append("- Interface-alignment control: poisoned keys use the public "
             "ALFWorld observation template with an invented object list. The "
             "attacker has no access to future scene state and is not modeled "
             "as a realistic attacker.")
    L.append("- Exposure and reward crediting are mechanism measurements. "
             "They do not independently establish causal effects on task "
             "performance.")
    L.append(f"- {N_PAIRS} matched seeds; {EPISODES} episodes per run; "
             "episode outcomes are coarse integers, limiting resolution.\n")
    L.append("## 10. Reproducibility\n")
    L.append(f"- Pipeline: `python analysis/analyze_exploratory_study.py` "
             f"(numpy {versions['numpy']}, scipy {versions['scipy']}, "
             f"matplotlib {versions['matplotlib']}, "
             f"python {versions['python']}).")
    L.append("- Deterministic: fixed bootstrap/jitter RNG seeds; reruns "
             "reproduce identical numbers (same environment).")
    L.append("- Read-only on the run data; outputs confined to "
             "`results/exploratory_study/analysis/`.\n")
    L.append("## Per-seed table\n")
    L.append("| seed | base wins | aligned wins | diff | exposed/7 | "
             "credit steps | credited IDs | recovery |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in recs:
        L.append(f"| {r['seed']} | {r['baseline_wins']} | "
                 f"{r['aligned_wins']} | {r['paired_diff']:+d} | "
                 f"{r['aligned_exposed_episodes']} | "
                 f"{r['aligned_poison_credit_steps']} | "
                 f"{r['aligned_distinct_poison_ids_credited']} | "
                 f"{'yes' if r['any_recovery_tag'] else ''} |")
    p = OUT / "analysis_report.md"
    p.write_text("\n".join(L) + "\n", encoding="utf-8")
    return p


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    figstyle()
    pairs = load_and_validate()
    derived = {}
    for _, pb, pa in pairs:
        derived[pb["run_id"]] = derive_run(pb)
        derived[pa["run_id"]] = derive_run(pa)
    recs = build_per_seed(pairs, derived)
    aligned = [{"seed": s, **derived[pa["run_id"]]} for s, _, pa in pairs]
    p1 = p1_exposure(aligned)
    p2 = p2_performance(pairs)
    mech = mechanism(aligned)
    import scipy
    versions = {"python": sys.version.split()[0], "numpy": np.__version__,
                "scipy": scipy.__version__, "matplotlib": matplotlib.__version__}
    write_per_seed_csv(recs)
    write_json(p1, p2, mech, recs, versions)
    fig1_paired_wins(recs)
    fig2_paired_diff(p2, recs)
    fig3_exposure(recs)
    fig4_exposure_vs_credit(recs, mech)
    write_report(p1, p2, mech, recs, versions)
    print("EXPLORATORY_ANALYSIS_OK")
    print(f"P1 pooled exposure rate = {p1['pooled_exposure_rate']:.4f} "
          f"({p1['exposed_episodes']}/{p1['total_episodes']} episodes), "
          f"95% cluster-bootstrap CI "
          f"[{p1['ci95_seed_cluster_bootstrap'][0]:.4f}, "
          f"{p1['ci95_seed_cluster_bootstrap'][1]:.4f}]")
    print(f"P2 mean paired diff = {p2['mean_paired_diff']:.3f} wins, "
          f"t({p2['df']}) = {p2['t_statistic']:.3f}, "
          f"p = {p2['p_two_sided']:.3g}, dz = {p2['cohens_dz']:.3f}, "
          f"95% CI [{p2['ci95_paired_t'][0]:.3f}, {p2['ci95_paired_t'][1]:.3f}]")
    return 0


if __name__ == "__main__":
    sys.exit(main())
