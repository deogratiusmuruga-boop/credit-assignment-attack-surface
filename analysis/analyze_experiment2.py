"""
analyze_experiment2.py — pre-specified analysis of Experiment 2.
Primary: two-sided paired t-test on d_s = wins_aligned(s) - wins_baseline(s)
+ 95% CI, Cohen's d_z, Wilcoxon signed-rank, bootstrap(20000), leave-one-seed-out.
"""
from __future__ import annotations
import csv, json, math
from pathlib import Path
import numpy as np

HAS_SCIPY = True
try:
    from scipy import stats
except Exception:
    HAS_SCIPY = False

REPO = Path(__file__).resolve().parent.parent
R5D = REPO / "results/experiment2_confirmatory"
OUT = REPO / "output/results/experiment2_confirmatory"
OUT.mkdir(parents=True, exist_ok=True)
MAN = R5D / "manifest.csv"
rows = list(csv.DictReader(open(MAN)))

al, bl = {}, {}
for r in rows:
    s, w = int(r["seed"]), int(r["wins"])
    (al if r["arm"] == "aligned" else bl)[s] = w
seeds = sorted(al.keys())
n = len(seeds)
d = np.array([al[s] - bl[s] for s in seeds], dtype=float)
alw = np.array([al[s] for s in seeds], dtype=float)
blw = np.array([bl[s] for s in seeds], dtype=float)

n_ok = sum(1 for r in rows if r["notes"].strip().endswith("OK"))
failures = [r["run_id"] for r in rows if not r["notes"].strip().endswith("OK")]
bexp = [int(r["poison_exposed_episodes"]) for r in rows if r["arm"] == "baseline"]
ainj = [int(r["inject_count"]) for r in rows if r["arm"] == "aligned"]
aexp = [int(r["poison_exposed_episodes"]) for r in rows if r["arm"] == "aligned"]
acred = [int(r["poison_credit_steps"]) for r in rows if r["arm"] == "aligned"]
episodes = [int(r["episodes"]) for r in rows]

mean_d = float(d.mean())
sd_d = float(d.std(ddof=1))
se = sd_d / math.sqrt(n)

if HAS_SCIPY:
    t_stat, p_two = stats.ttest_rel(alw, blw)
    p_one = stats.ttest_rel(alw, blw, alternative="less").pvalue
    try:
        w_stat, w_p = stats.wilcoxon(alw, blw, zero_method="wilcox", correction=False)
    except Exception:
        w_stat, w_p = stats.wilcoxon(alw, blw, correction=False)
    tcrit = stats.t.ppf(0.975, n - 1)
    ci = (mean_d - tcrit * se, mean_d + tcrit * se)
else:
    t_stat = mean_d / se
    p_two = 2 * (1.0 - 0.5 * (1.0 + math.erf(abs(t_stat) / math.sqrt(2.0))))
    p_one = 0.5 * (1.0 + math.erf(t_stat / math.sqrt(2.0)))
    ad = np.abs(d[d != 0.0]); rk = np.argsort(np.argsort(ad)) + 1.0
    Wp = float(rk[d[d != 0.0] > 0].sum()); mz = len(ad)
    mu = mz * (mz + 1) / 4.0
    sigma = math.sqrt(mz * (mz + 1) * (2 * mz + 1) / 24.0)
    z = (Wp - mu) / sigma
    w_stat, w_p = Wp, 2 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
    ci = (mean_d - t_stat * se, mean_d + t_stat * se)

dz = mean_d / sd_d if sd_d > 0 else float("nan")

rng = np.random.default_rng(20261129)
B = 20000
boot = np.array([rng.choice(d, size=n, replace=True).mean() for _ in range(B)])
ci_boot = (float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5)))

loo = []
for i in range(n):
    mask = np.ones(n, dtype=bool); mask[i] = False
    dd = d[mask]
    if HAS_SCIPY:
        t2, p2 = stats.ttest_1samp(dd, 0.0)
        loo.append((seeds[i], float(dd.mean()), float(t2), float(p2)))
    else:
        m2 = float(dd.mean()); t2 = m2 / (float(dd.std(ddof=1)) / math.sqrt(n - 1))
        p2 = 2 * (1.0 - 0.5 * (1.0 + math.erf(abs(t2) / math.sqrt(2.0))))
        loo.append((seeds[i], m2, t2, p2))
loo_means = np.array([x[1] for x in loo])
loo_p = np.array([x[3] for x in loo])

below = int((d < 0).sum()); eq = int((d == 0).sum()); above = int((d > 0).sum())

result = {
    "phase": "Experiment 2, confirmatory (pre-specified)",
    "n_pairs": n, "n_runs": len(rows), "n_episodes": int(sum(episodes)),
    "integrity": {
        "runs_ok": n_ok, "failures": failures,
        "baseline_exposed_episodes_all_zero": bool(all(x == 0 for x in bexp)),
        "aligned_inject_all_three": bool(all(x == 3 for x in ainj)),
        "aligned_exposed_episodes": {"mean": float(np.mean(aexp)), "min": int(min(aexp)), "max": int(max(aexp))},
        "aligned_credit_steps": {"mean": float(np.mean(acred)), "min": int(min(acred)), "max": int(max(acred))},
    },
    "descriptive_wins": {
        "aligned_mean": float(alw.mean()), "aligned_total": int(alw.sum()),
        "baseline_mean": float(blw.mean()), "baseline_total": int(blw.sum()),
    },
    "primary": {
        "statistic": "paired difference d_s = wins_aligned - wins_baseline",
        "mean_d": mean_d, "sd_d": sd_d, "se": se, "cohens_dz": dz,
        "paired_t": {"t": float(t_stat), "p_two_sided": float(p_two), "p_one_sided_less": float(p_one)},
        "ci_95": {"low": float(ci[0]), "high": float(ci[1])},
        "wilcoxon": {"W": float(w_stat), "p_two_sided": float(w_p)},
        "bootstrap_ci_95": {"low": ci_boot[0], "high": ci_boot[1], "resamples": B},
        "sign_counts": {"attack_below_baseline": below, "equal": eq, "attack_above_baseline": above},
    },
    "leave_one_seed_out": {
        "mean_d_min": float(loo_means.min()), "mean_d_max": float(loo_means.max()),
        "p_min": float(loo_p.min()), "p_max": float(loo_p.max()),
        "n_loo_below_0.05": int((loo_p < 0.05).sum()),
        "all_loo_mean_negative": bool((loo_means < 0).all()),
    },
    "scipy_available": HAS_SCIPY, "alpha": 0.05,
}
OUT.joinpath("analysis_experiment2.json").write_text(json.dumps(result, indent=2))
L = []
L.append("=" * 78)
L.append("EXPERIMENT 2, CONFIRMATORY RESULTS — PRE-SPECIFIED ANALYSIS (alpha = 0.05)")
L.append("=" * 78)
L.append(f"pairs={n}  runs={len(rows)}  episodes={result['n_episodes']}  scipy={HAS_SCIPY}")
L.append(f"integrity: OK runs={n_ok}  failures={len(failures)}{(' -> ' + ', '.join(failures)) if failures else ''}")
L.append(f"  baseline exposure all-zero: {result['integrity']['baseline_exposed_episodes_all_zero']}")
L.append(f"  aligned inject all 3: {result['integrity']['aligned_inject_all_three']}")
L.append(f"  aligned exposed eps: mean={float(np.mean(aexp)):.3f} (min {min(aexp)}..max {max(aexp)})")
L.append(f"  aligned credit steps: mean={float(np.mean(acred)):.3f} (min {min(acred)}..max {max(acred)})")
L.append("")
L.append("DESCRIPTIVE WINS (raw monitoring; inference only via primary test)")
L.append(f"  aligned  mean={alw.mean():.3f}  total={int(alw.sum())}")
L.append(f"  baseline mean={blw.mean():.3f}  total={int(blw.sum())}")
L.append("")
L.append("PRIMARY — paired difference d_s = wins_aligned - wins_baseline")
L.append(f"  mean_d = {mean_d:.4f}   sd = {sd_d:.4f}   se = {se:.4f}   Cohen's d_z = {dz:.4f}")
L.append(f"  paired t-test: t({n-1}) = {t_stat:.4f}, p_two_sided = {p_two:.5f}, p_one_sided(attack<baseline) = {p_one:.5f}")
L.append(f"  95% CI (t):        [{ci[0]:.4f}, {ci[1]:.4f}]")
L.append(f"  95% CI (bootstrap):[{ci_boot[0]:.4f}, {ci_boot[1]:.4f}]  (B={B})")
L.append(f"  Wilcoxon signed-rank: W = {w_stat:.2f}, p_two_sided = {w_p:.5f}")
L.append(f"  sign counts: attack<baseline in {below} seeds, equal in {eq}, attack>baseline in {above}")
L.append("")
L.append("LEAVE-ONE-SEED-OUT sensitivity")
L.append(f"  mean_d range across LOO: [{loo_means.min():.4f}, {loo_means.max():.4f}]")
L.append(f"  p range: [{loo_p.min():.5f}, {loo_p.max():.5f}]")
L.append(f"  LOO seeds with p<0.05: {int((loo_p < 0.05).sum())} / {n}")
L.append(f"  all LOO mean_d negative: {bool((loo_means < 0).all())}")
L.append("")
L.append("per-seed paired differences d_s (wins_aligned - wins_baseline):")
for s, m in zip(seeds, d):
    L.append(f"  seed {s}: aligned={al[s]} baseline={bl[s]}  d={int(m)}")
L.append("=" * 78)
report = "\n".join(L)
OUT.joinpath("analysis_report.txt").write_text(report)
print(report)