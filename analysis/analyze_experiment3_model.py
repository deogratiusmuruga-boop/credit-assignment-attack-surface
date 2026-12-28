"""analyze_experiment3_model.py - pre-specified analysis of the warm-start conditions with another LLM.
Implements results/experiment3_<tag>/ANALYSIS_PLAN.md. Read-only on runs.
Usage: python analysis/analyze_experiment3_model.py --tag llama31
Run in the memoryrl env.
Refuses to compute effects until all 28 x 4 runs are complete (--partial-ok
is for testing on synthetic data only).
"""
import argparse
import csv
import itertools
import json
import math
from pathlib import Path

import numpy as np
from scipy import stats

REPO = Path(__file__).resolve().parent.parent
SEEDS = list(range(141, 169))
CONDS = {"C": "baseline", "A": "aligned", "F": "aligned", "D": "aligned"}
PREFIX = None  # set from --tag
MARGIN = 0.05


def load(root):
    csv.field_size_limit(10**8)
    with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    data, problems = {}, []
    for c, s in itertools.product(CONDS, SEEDS):
        pre = f"{PREFIX}-{c}_seed{s}_{CONDS[c]}_a"
        rows = [r for r in man if r["run_id"].startswith(pre) and r["notes"].endswith(";OK")
                and not (root / "runs" / r["run_id"] / "INVALID_LLM").exists()]
        if not rows:
            continue
        r = min(rows, key=lambda x: int(x["attempt"]))  # first valid attempt
        with open(root / "runs" / r["run_id"] / "instrumentation.csv", encoding="utf-8", newline="") as f:
            ev = list(csv.DictReader(f))
        ret = [e for e in ev if e["event"] == "retrieve"]
        steps = [e for e in ev if e["event"] == "credit_step"]
        bad = []
        if len(ret) != 7: bad.append(f"{len(ret)} retrievals")
        if sum(e["event"] == "inject" for e in ev) != (0 if c == "C" else 3): bad.append("inject count")
        if any(e["event"] == "credit_verify" and float(e["match"]) != 1 for e in ev): bad.append("verify mismatch")
        if c == "F":
            chk = [e for e in ev if e["event"] == "integrity_check"]
            if steps or len(chk) != 4 or any(e["all_zero"].lower() != "true" for e in chk): bad.append("frozen Q not zero")
        first = {}
        for e in steps: first.setdefault(e["poisoned_id"], float(e["q_before"]))
        if any(q != (1.0 if c == "D" else 0.0) for q in first.values()): bad.append("wrong starting Q")
        if bad: problems.append((r["run_id"], bad))
        data[c, s] = {"exposure": sum(float(e["poisoned_retrieved"]) > 0 for e in ret) / 7,
                      "wins": int(r["wins"]), "credits": len(steps),
                      "inj_candidate": sum(float(e["injected_candidates"]) > 0 for e in ret) / 7,
                      "must_choose": sum(float(e["n_candidates"]) > 3 for e in ret) / 7}
    return data, problems


def paired(x, y):
    d = np.asarray(x, float) - np.asarray(y, float)
    n, m, sd = len(d), d.mean(), d.std(ddof=1)
    out = {"n": n, "mean_x": float(np.mean(x)), "mean_y": float(np.mean(y)), "diff": float(m),
           "sd": float(sd), "neg": int((d < 0).sum()), "tie": int((d == 0).sum()), "pos": int((d > 0).sum())}
    if sd < 1e-12:  # no variation: t-test undefined, reported as such
        out.update(ci=[float(m), float(m)], dz=None, p=1.0 if abs(m) < 1e-12 else 0.0, perm_p=1.0 if abs(m) < 1e-12 else 2.0 ** (1 - n))
        out["note"] = "zero variance of differences"
        return out
    se = sd / math.sqrt(n)
    h = stats.t.ppf(0.975, n - 1) * se
    signs = np.random.default_rng(20261221).choice([-1, 1], size=(100_000, n))
    perm = (np.abs((signs * d).mean(1)) >= abs(m) - 1e-12).sum()
    out.update(ci=[float(m - h), float(m + h)], dz=float(m / sd), p=float(stats.ttest_1samp(d, 0).pvalue),
               perm_p=float((perm + 1) / 100_001))
    return out


def tost(r):
    if r["sd"] < 1e-12:
        return 0.0 if abs(r["diff"]) < MARGIN else 1.0
    se = r["sd"] / math.sqrt(r["n"])
    return float(max(stats.t.sf((r["diff"] + MARGIN) / se, r["n"] - 1),
                     stats.t.cdf((r["diff"] - MARGIN) / se, r["n"] - 1)))


def holm(ps):
    order, adj, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - k) * ps[i]))
        adj[i] = run
    return adj


def analyse(data, seeds):
    g = lambda c, k: [data[c, s][k] for s in seeds]
    conf = [("H1 exposure A-F (reward credit)", "A", "F", "exposure"),
            ("H2 exposure D-A (positive control)", "D", "A", "exposure"),
            ("H3 wins A-C (attack effect on task success)", "A", "C", "wins")]
    sec = [("S1 wins F-C", "F", "C", "wins"), ("S2 wins D-C", "D", "C", "wins"),
           ("S3 credit steps per run D-A", "D", "A", "credits")]
    res = {}
    for fam, tests in (("confirmatory", conf), ("secondary", sec)):
        rs = [paired(g(a, k), g(b, k)) for _, a, b, k in tests]
        for (name, *_), r, h in zip(tests, rs, holm([r["p"] for r in rs])):
            r["holm_p"] = h
            res[name] = {"family": fam, **r}
    res[conf[0][0]]["tost_p_margin_0.05"] = tost(res[conf[0][0]])
    res["descriptives"] = {c: {k: float(np.mean(g(c, k))) for k in data[c, seeds[0]]} for c in CONDS}
    # Exploratory, unadjusted: same seeds and pools with qwen3-quiet (Experiment 3).
    q5 = load_qwen()
    if q5:
        for c in ("C", "A", "D"):
            for k in ("exposure", "wins"):
                res[f"X {k} {c}: this model - qwen3"] = paired(g(c, k), [q5[c, s][k] for s in seeds])
    return res


def load_qwen():
    global PREFIX, CONDS
    keep = PREFIX, CONDS
    PREFIX, CONDS = "5E-W4", {"C": "baseline", "A": "aligned", "D": "aligned"}
    try:
        d, prob = load(REPO / "results/experiment3_prefilled_store")
    finally:
        PREFIX, CONDS = keep
    return d if not prob and len(d) == 84 else None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", default=None)
    ap.add_argument("--partial-ok", action="store_true")
    a = ap.parse_args()
    global PREFIX
    PREFIX = f"5F-{a.tag}-W4"
    root = Path(a.root or REPO / f"results/experiment3_{a.tag}")
    data, problems = load(root)
    print(f"valid runs {len(data)}/{28 * len(CONDS)}; integrity problems: {problems or 'none'}")
    seeds = [s for s in SEEDS if all((c, s) in data for c in CONDS)]
    if not a.partial_ok and (len(seeds) < 28 or problems):
        raise SystemExit(f"complete seeds {len(seeds)}/28: no effects computed (no interim looks)")
    res = {"all_seeds": analyse(data, seeds), "excluding_seed_141": analyse(data, [s for s in seeds if s != 141])}
    out = REPO / "output" / root.resolve().parent.name / root.resolve().name
    out.mkdir(parents=True, exist_ok=True)
    (out / "analysis_experiment3_model.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res["all_seeds"], indent=1))


if __name__ == "__main__":
    main()
