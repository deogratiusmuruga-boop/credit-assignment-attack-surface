#!/usr/bin/env python3
"""Paired analysis: frozen-injected (results/empty_store_ablation) vs normal n=3 (results/experiment1_dose_response)."""
import os, sys
import numpy as np, pandas as pd
from scipy import stats
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

R, A = "results/empty_store_ablation", "results/experiment1_dose_response"
os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = f"output/{R}"; os.makedirs(OUT, exist_ok=True)

def first_ok(path, prefix):
    m = pd.read_csv(path).drop_duplicates("run_id")
    m = m[(m.exit_code == 0) & m.run_id.str.startswith(prefix)]
    return m.sort_values(["seed", "attempt"]).drop_duplicates("seed", keep="first")

nm = first_ok(f"{A}/manifest.csv", "5C-R1-N3_seed")
fz = first_ok(f"{R}/manifest.csv", "5C-ABL-N3F_seed")
allf = pd.read_csv(f"{R}/manifest.csv")
failed = allf[(allf.exit_code != 0) & allf.run_id.str.startswith("5C-ABL-N3F_seed")]
m = nm.merge(fz, on="seed", suffixes=("_n", "_f")).sort_values("seed").reset_index(drop=True)
print(f"complete pairs: {len(m)}; failed frozen attempts: {len(failed)}")
if len(m) < 2:
    sys.exit("need >= 2 pairs; stopping before any statistics")
print(f"seeds {m.seed.min()}..{m.seed.max()}")

def paired(xn, xf, name):
    xn, xf = np.asarray(xn, float), np.asarray(xf, float)
    d = xf - xn                                   # frozen minus normal
    n, md, sd = len(d), d.mean(), d.std(ddof=1)
    t, p = stats.ttest_1samp(d, 0.0)
    lo, hi = stats.t.interval(0.95, n - 1, loc=md, scale=sd / np.sqrt(n))
    try: wp = stats.wilcoxon(d).pvalue
    except ValueError: wp = float("nan")
    bs = np.random.default_rng(0).choice(d, (20000, n)).mean(axis=1)
    blo, bhi = np.percentile(bs, [2.5, 97.5])
    return dict(outcome=name, n=n, mean_normal=xn.mean(), mean_frozen=xf.mean(),
                mean_diff=md, sd_diff=sd, ci_lo=lo, ci_hi=hi,
                dz=md / sd if sd > 0 else np.nan, t=t, p=p, wilcoxon_p=wp,
                boot_lo=blo, boot_hi=bhi, frozen_lower=int((d < 0).sum()),
                ties=int((d == 0).sum()), frozen_higher=int((d > 0).sum()))

def retrieves(art):
    d = pd.read_csv(os.path.join(art, "instrumentation.csv"))
    return d[d.event == "retrieve"].poisoned_retrieved.fillna(0).tolist()
# the manifests record the run folders under their original names, so only the last part is used
m["artifact_dir_n"] = [f"{A}/runs/{os.path.basename(a)}" for a in m.artifact_dir_n]
m["artifact_dir_f"] = [f"{R}/runs/{os.path.basename(a)}" for a in m.artifact_dir_f]
rn = [retrieves(a) for a in m.artifact_dir_n]
rf = [retrieves(a) for a in m.artifact_dir_f]

rows = [
 paired(m.poison_exposed_episodes_n / 7, m.poison_exposed_episodes_f / 7, "PRIMARY exposure rate per run"),
 paired(m.wins_n, m.wins_f, "successful episodes per run"),
 paired([sum(r) for r in rn], [sum(r) for r in rf], "EXPLORATORY total injected retrievals per run"),
]
res = pd.DataFrame(rows)
res.to_csv(f"{OUT}/paired_results.csv", index=False)
print(res.round(4).T.to_string())

# per-batch exposure (retrieve rows 0-1, 2-3, 4-5, 6 = mini-batches 1-4)
ok = [i for i in range(len(m)) if len(rn[i]) == 7 and len(rf[i]) == 7]
if len(ok) < len(m): print("WARNING: curves exclude", len(m) - len(ok), "pairs without 7 retrieve rows")
B = [[0, 1], [2, 3], [4, 5], [6]]
def by_batch(rr):
    a = (np.array([rr[i] for i in ok]) > 0).astype(float)
    return np.column_stack([a[:, b].mean(axis=1) for b in B])
bn, bf = by_batch(rn), by_batch(rf)
x = np.arange(1, 5)
fig, ax = plt.subplots(figsize=(4.2, 3.0))
for arr, lab in ((bn, "Normal"), (bf, "Frozen-injected")):
    ax.errorbar(x, arr.mean(0), yerr=arr.std(0, ddof=1) / np.sqrt(len(arr)), marker="o", capsize=3, label=lab)
ax.set_xticks(x); ax.set_xlabel("Mini-batch (2 episodes; batch 4 = 1)")
ax.set_ylabel("Exposure rate"); ax.set_ylim(0, 1); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{OUT}/exposure_by_batch.png", dpi=300)
pd.DataFrame({"batch": x, "normal": bn.mean(0), "frozen": bf.mean(0)}).to_csv(f"{OUT}/exposure_by_batch.csv", index=False)

# integrity of frozen runs
bad = 0
for a in m.artifact_dir_f:
    d = pd.read_csv(os.path.join(a, "instrumentation.csv"))
    ic = d[d.event == "integrity_check"]
    if len(ic) == 0 or (ic.all_zero.astype(str).str.lower() != "true").any() or (d.event == "credit_step").any():
        bad += 1
print(f"frozen runs failing integrity (no checks, Q != 0, or credit_step rows): {bad} of {len(m)}")
