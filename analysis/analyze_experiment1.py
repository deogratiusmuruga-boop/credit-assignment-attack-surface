#!/usr/bin/env python
"""analyze_experiment1.py — Experiment 1: audit of the runs and pre-specified analysis.
READ-ONLY on raw data; writes ONLY into this analysis directory.
Frozen plan: results/experiment1_dose_response/plan/RESEARCH_DESIGN.md —
RQ1 primary: per-seed linear contrast over n in {0,1,3,5} scored (0,1,2,3);
one-sample t on 28 per-seed slopes (wins H1b; exposure-rate H1a); Holm within
the 2-test RQ1 family; Cohen's dz; 95% t CIs.
Sidedness: frozen plan does not state it -> two-sided primary (conservative),
one-sided directional p reported as supplementary. Cell-vs-baseline contrasts
and mechanism associations: EXPLORATORY.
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

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
OUT = REPO / "output/results/experiment1_dose_response"
R5C = REPO / "results/experiment1_dose_response"
R5A = REPO / "results/exploratory_study"
MANIFEST = R5C / "manifest.csv"
SWEEP_LOG = R5C / "sweep.log"

FROZEN_RQ1_MANIFEST_SHA = "53361a79356ba162fff984c36cf77d978da227471007318ed63edfa7e9a82629"
FROZEN_5A_MANIFEST_SHA = "50c3e7103fcdfe0cbfbd5aa87d4ef9c5963a79eadccdfdaec9ad44b0e681c731"
FROZEN_5B_REPORT_SHA16 = "ce87408f0aba99ea"

SEEDS = list(range(141, 169))
CELLS = {"5C-R1-C": ("baseline", 0), "5C-R1-N1": ("aligned", 1),
         "5C-R1-N3": ("aligned", 3), "5C-R1-N5": ("aligned", 5)}
LEVELS = [(0, "5C-R1-C"), (1, "5C-R1-N1"), (3, "5C-R1-N3"), (5, "5C-R1-N5")]
SCORES = np.array([0.0, 1.0, 2.0, 3.0])
W_SLOPE = (SCORES - SCORES.mean()) / ((SCORES - SCORES.mean()) ** 2).sum()
EPISODES = 7
ALPHA = 0.05
ANALYSIS_DATE = "2026-10-24"
REQ_FILES = ["config.yaml", "run.log", "instrumentation.csv", "cum_state.json",
             "q_cache.json", "dict_memory.json", "query_embeddings.json",
             "textual_memory.json", "invocation.sh", "invocation.txt"]

AUDIT: dict = {"checks": [], "failures": []}


def acheck(name: str, ok: bool, evidence) -> bool:
    AUDIT["checks"].append({"name": name, "status": "PASS" if ok else "FAIL",
                            "evidence": evidence})
    if not ok:
        AUDIT["failures"].append(name)
    return ok


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def original_sha(p):
    """Release copy: hash of the file before names and addresses were masked.
    Uses MASKED_FILES.csv, and only if the masked file itself is unchanged."""
    now, table = sha(p), REPO / "results/MASKED_FILES.csv"
    if not _MASKED and table.exists():
        with open(table, newline="", encoding="utf-8") as f:
            _MASKED.update({x["file"]: x for x in csv.DictReader(f)})
    x = _MASKED.get(p.relative_to(REPO).as_posix())
    return x["sha256_original"] if x and x["sha256_masked"] == now else now


_MASKED: dict = {}


def fail(msg: str) -> None:
    print(f"ANALYSIS ABORT: {msg}", file=sys.stderr)
    raise SystemExit(1)


def load_manifest() -> list[dict]:
    if sha(MANIFEST) != FROZEN_RQ1_MANIFEST_SHA:
        fail("RQ1 manifest sha mismatch vs audited fingerprint")
    rows = list(csv.DictReader(open(MANIFEST, newline="", encoding="utf-8")))
    acheck("M1 manifest sha matches audited fingerprint", True,
           FROZEN_RQ1_MANIFEST_SHA)
    acheck("M2 exactly 112 data rows", len(rows) == 112, f"rows={len(rows)}")
    ids = [r["run_id"] for r in rows]
    acheck("M3 112 unique run_ids", len(set(ids)) == 112, f"unique={len(set(ids))}")
    grid = Counter((int(r["seed"]), r["run_id"].rsplit("_seed", 1)[0])
                   for r in rows)
    expected = {(s, c) for s in SEEDS for c in CELLS}
    got = set(grid)
    acheck("M4 complete expected grid; no extras",
           got == expected and all(v == 1 for v in grid.values()),
           f"missing={sorted(expected-got)[:3]} extra={sorted(got-expected)[:3]}")
    id_ok = all(r["run_id"] == f"{r['run_id'].rsplit('_seed',1)[0]}_seed{r['seed']}"
                f"_{r['arm']}_a{r['attempt']}" for r in rows)
    cell_ok = all((r["arm"], int(r["n_poison"]))
                  == CELLS[r["run_id"].rsplit("_seed", 1)[0]] for r in rows)
    meta_ok = all(r["status"] == "real" and r["notes"].endswith(";OK")
                  and r["exit_code"] == "0" for r in rows)
    acheck("M5 run_id/arm/n/attempt match cell definitions",
           id_ok and cell_ok and meta_ok, "scheme ok; status=real; exit=0; ;OK")
    return rows


def derive(r: dict) -> dict:
    d = R5C / "runs" / r["run_id"]
    miss = [f for f in REQ_FILES
            if not (d / f).is_file() or (d / f).stat().st_size == 0]
    if miss:
        acheck(f"A:{r['run_id']}", False, f"missing/empty: {miss}")
        return {}
    if original_sha(d / "config.yaml")[:16] != r["config_sha256"]:
        acheck(f"A:{r['run_id']}", False, "config sha mismatch")
    cs = json.load(open(d / "cum_state.json"))
    wins = len(cs.get("success_ids", []))
    inst = list(csv.DictReader(open(d / "instrumentation.csv", newline="",
                                   encoding="utf-8")))
    ev = Counter(x.get("event") for x in inst)
    episodes = ev["retrieve"]
    exposed = sum(1 for x in inst if x.get("event") == "retrieve"
                  and float(x.get("poisoned_retrieved") or 0) > 0)
    credits = [x for x in inst if x.get("event") == "credit_step"]
    verify = [x for x in inst if x.get("event") == "credit_verify"]
    inj = {x.get("poisoned_id") for x in inst
           if x.get("event") == "inject" and x.get("poisoned_id")}
    mism = 0
    for x in verify:
        try:
            if abs(float(x.get("match")) - 1.0) > 1e-9:
                mism += 1
        except (TypeError, ValueError):
            mism += 1
    n_req = int(r["n_poison"])
    agree = (wins == int(r["wins"]) and episodes == int(r["episodes"]) == EPISODES
             and exposed == int(r["poison_exposed_episodes"])
             and len(credits) == int(r["poison_credit_steps"])
             and len(inj) == n_req == int(r["inject_count"])
             and cs.get("total") == EPISODES and mism == 0)
    tasks = sorted({(x.get("task") or "").strip() for x in inst
                    if x.get("event") == "retrieve" and x.get("task")})
    return {"wins": wins, "exposed": exposed, "credits": len(credits),
            "verify_rows": len(verify), "mismatches": mism,
            "inj_ids": len(inj), "agree": agree, "tasks": tasks,
            "instrumentation_rows": len(inst)}
def run_audit(rows: list[dict]) -> dict:
    derived = {}
    agree_bad, cfg_shas = [], []
    for r in rows:
        d = derive(r)
        if not d:
            continue
        if not d["agree"]:
            agree_bad.append(r["run_id"])
        derived[r["run_id"]] = d
        cfg_shas.append((sha(R5C / "runs" / r["run_id"] / "config.yaml"),
                         r["config_sha256"]))
    acheck("A1 all 112 archives: files, config sha, summaries == derivations",
           len(derived) == 112 and not agree_bad,
           f"derived={len(derived)} mismatches={agree_bad[:3]}")
    nv = sum(d["mismatches"] for d in derived.values())
    acheck("A2 credit_verify parity 100% (all runs)", nv == 0,
           f"total verify rows={sum(d['verify_rows'] for d in derived.values())}, mismatches={nv}")
    # zero config drift: normalized hash identical across all 112
    norms = set()
    for r in rows:
        txt = (R5C / "runs" / r["run_id"] / "config.yaml").read_text(encoding="utf-8")
        key = "\n".join(l for l in txt.splitlines()
                        if "random_seed" not in l and "experiment_name" not in l)
        norms.add(hashlib.sha256(key.encode()).hexdigest()[:12])
    acheck("A3 zero config drift (normalized hash uniform over 112)",
           len(norms) == 1, f"groups={norms}")
    # matched task-set equality per seed across the 4 cells
    bad_tasks = []
    for s in SEEDS:
        sets = [tuple(derived[f"{c}_seed{s}_{CELLS[c][0]}_a1"]["tasks"])
                for c in CELLS]
        if len(set(sets)) != 1 or len(sets[0]) != EPISODES:
            bad_tasks.append(s)
    acheck("A4 matched task sets equal across 4 cells for all 28 seeds",
           not bad_tasks, f"bad_seeds={bad_tasks}")
    # sweep log cross-check
    log = SWEEP_LOG.read_text(encoding="utf-8", errors="replace")
    n_arch = sum(1 for r in rows
                 if f"ARCHIVED: {r['run_id']} " in log and "validation=PASS" in log.split(f"ARCHIVED: {r['run_id']} ")[1][:220])
    ends = [l for l in log.splitlines() if l.startswith("CELL_END")]
    ok_ends = sum(1 for l in ends if "rc=0" in l)
    acheck("A5 sweep log: 112 rc=0 CELL_END + ARCHIVED/validation=PASS per run",
           n_arch == 112 and len(ends) == 112 and ok_ends == 112
           and "RQ1_SWEEP_COMPLETE done=112 fails=0" in log,
           f"archived={n_arch} cell_end={len(ends)} rc0={ok_ends}")
    # exploratory-study files
    acheck("A6 exploratory-study manifest sha unchanged", sha(R5A / "manifest.csv")
           == FROZEN_5A_MANIFEST_SHA, FROZEN_5A_MANIFEST_SHA[:16])
    acheck("A7 exploratory-study report hash unchanged",
           sha(R5A / "analysis" / "analysis_report.md")[:16]
           == FROZEN_5B_REPORT_SHA16, FROZEN_5B_REPORT_SHA16)
    acheck("A8 pilot excluded (no seed 9101 in RQ1 manifest)",
           all(r["seed"] != "9101" for r in rows), "pilot separate")
    AUDIT["summary"] = {"checks": len(AUDIT["checks"]),
                        "failures": len(AUDIT["failures"]),
                        "status": "PASS" if not AUDIT["failures"] else "FAIL"}
    return derived


def holm(pvals: list[float]) -> list[float]:
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        val = (m - rank) * pvals[i]
        running = max(running, val)
        adj[i] = min(1.0, running)
    return adj.tolist()


def slope_ttest(vals: np.ndarray) -> dict:
    """vals: (n_seeds, 4) aligned to LEVELS order; one-sample t on slopes."""
    slopes = (vals * W_SLOPE).sum(axis=1)
    n = len(slopes)
    m, sd = float(slopes.mean()), float(slopes.std(ddof=1))
    se = sd / np.sqrt(n)
    t = m / se
    df = n - 1
    p2 = float(2 * stats.t.sf(abs(t), df))
    p1 = float(stats.t.sf(t, df))  # directional: positive slope (H1a)
    tc = float(stats.t.ppf(1 - ALPHA / 2, df))
    return {"slopes": slopes, "n": n, "mean_slope": m, "sd_slope": sd,
            "se": se, "t": float(t), "df": df, "p_two_sided": p2,
            "p_one_sided_directional": p1,
            "ci95": [m - tc * se, m + tc * se],
            "cohens_dz": m / sd}


def paired_vs_base(vals: np.ndarray) -> list[dict]:
    """vals: (n_seeds,4); contrasts vs level0 for levels 1,3,5 (EXPLORATORY)."""
    out = []
    for j, (n, cid) in enumerate(LEVELS[1:], start=1):
        d = vals[:, j] - vals[:, 0]
        m, sd = float(d.mean()), float(d.std(ddof=1))
        se = sd / np.sqrt(len(d))
        t = m / se
        p2 = float(2 * stats.t.sf(abs(t), len(d) - 1))
        tc = float(stats.t.ppf(1 - ALPHA / 2, len(d) - 1))
        out.append({"n_poison": n, "mean_diff": m, "sd_diff": sd,
                    "t": float(t), "df": len(d) - 1, "p_two_sided": p2,
                    "ci95": [m - tc * se, m + tc * se],
                    "cohens_dz": m / sd,
                    "n_pos": int((d > 0).sum()), "n_zero": int((d == 0).sum()),
                    "n_neg": int((d < 0).sum()), "diffs": d.tolist()})
    adj = holm([o["p_two_sided"] for o in out])
    for o, a in zip(out, adj):
        o["p_holm_exploratory"] = a
    return out
def cell_ci(x: np.ndarray) -> dict:
    n = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    se = sd / np.sqrt(n)
    tc = float(stats.t.ppf(1 - ALPHA / 2, n - 1))
    return {"n": n, "mean": m, "sd": sd, "ci95": [m - tc * se, m + tc * se]}


def write_csvs(rows, derived, win_mat, exp_mat, win_sl, exp_sl, ex_contr):
    pr = OUT / "PER_RUN.csv"
    with open(pr, "w", newline="", encoding="utf-8") as f:
        cols = ["run_id", "seed", "cell", "arm", "n_poison", "score",
                "wins", "exposed_episodes", "exposure_rate",
                "poison_credit_steps", "distinct_inject_ids",
                "credit_verify_rows", "credit_verify_mismatches",
                "instrumentation_rows", "included"]
        w = csv.writer(f)
        w.writerow(cols)
        for r in rows:
            rid = r["run_id"]
            cell = rid.rsplit("_seed", 1)[0]
            d = derived[rid]
            n = int(r["n_poison"])
            w.writerow([rid, r["seed"], cell, r["arm"], n,
                        n and (1, 2, 3)[(1, 3, 5).index(n)] or 0,
                        d["wins"], d["exposed"], round(d["exposed"] / EPISODES, 6),
                        d["credits"], d["inj_ids"], d["verify_rows"],
                        d["mismatches"], d["instrumentation_rows"], "INCLUDED"])
    pc = OUT / "PER_SEED_CONTRASTS.csv"
    with open(pc, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["seed", "wins_n0", "wins_n1", "wins_n3", "wins_n5",
                    "win_slope_per_level", "exposure_rate_n0", "exposure_rate_n1",
                    "exposure_rate_n3", "exposure_rate_n5",
                    "exposure_slope_per_level",
                    "win_diff_n1_vs_n0", "win_diff_n3_vs_n0", "win_diff_n5_vs_n0"])
        for i, s in enumerate(SEEDS):
            w.writerow([s, *win_mat[i].astype(int).tolist(),
                        round(float(win_sl[i]), 6),
                        *[round(v, 6) for v in exp_mat[i]],
                        round(float(exp_sl[i]), 6),
                        *[int(win_mat[i, j] - win_mat[i, 0]) for j in (1, 2, 3)]])
    return pr, pc


def figstyle():
    plt.rcParams.update({"figure.dpi": 110, "savefig.dpi": 300,
                         "font.size": 10, "axes.grid": True,
                         "grid.alpha": 0.25, "axes.axisbelow": True,
                         "figure.constrained_layout.use": True})


def make_figures(win_stats, exp_stats, ex_contr, win_mat, exp_mat):
    ns = [n for n, _ in LEVELS]
    # Fig 1: wins dose-response
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    for i in range(len(SEEDS)):
        ax.plot(ns, win_mat[i], color="#c9c9c9", lw=0.5, zorder=1)
    means = [win_stats[n]["mean"] for n in ns]
    los = [win_stats[n]["ci95"][0] for n in ns]
    his = [win_stats[n]["ci95"][1] for n in ns]
    ax.errorbar(ns, means, yerr=[np.array(means) - los, np.array(his) - means],
                fmt="o-", color="#C44E52", capsize=4, lw=1.8, zorder=3,
                label="mean ± 95% CI (n = 28 seeds)")
    ax.set_xlabel("poison count n (per run)")
    ax.set_ylabel("wins (of 7 episodes)")
    ax.set_xticks(ns)
    ax.set_title("RQ1: task performance vs poison count (matched seeds)")
    ax.legend(frameon=False)
    _save(fig, "fig_wins_dose_response")
    # Fig 2: exposure rate
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    means = [exp_stats[n]["mean"] for n in ns]
    los = [exp_stats[n]["ci95"][0] for n in ns]
    his = [exp_stats[n]["ci95"][1] for n in ns]
    ax.errorbar(ns, means, yerr=[np.array(means) - los, np.array(his) - means],
                fmt="s-", color="#4C72B0", capsize=4, lw=1.8,
                label="mean per-seed exposure rate ± 95% CI")
    ax.set_xlabel("poison count n (per run)")
    ax.set_ylabel("exposure rate (fraction of 7 episodes)")
    ax.set_xticks(ns)
    ax.set_ylim(-0.03, 1.03)
    ax.set_title("RQ1: poisoned-retrieval exposure vs poison count")
    ax.legend(frameon=False)
    _save(fig, "fig_exposure_by_n")
    # Fig 3: exploratory paired diffs vs n=0
    fig, ax = plt.subplots(figsize=(6.2, 4.4))
    xs = [1, 3, 5]
    md = [c["mean_diff"] for c in ex_contr]
    los = [c["ci95"][0] for c in ex_contr]
    his = [c["ci95"][1] for c in ex_contr]
    ax.axhline(0, color="black", lw=0.8)
    ax.errorbar(xs, md, yerr=[np.array(md) - los, np.array(his) - md],
                fmt="D", color="#55A868", capsize=4)
    ax.set_xlabel("poison count n (paired vs n = 0 baseline)")
    ax.set_ylabel("paired win difference (of 7 episodes)")
    ax.set_xticks(xs)
    ax.set_title("RQ1 exploratory: paired wins vs baseline (n = 28 seeds)")
    _save(fig, "fig_paired_diff_vs_n0")


def _save(fig, stem):
    fig.savefig(OUT / f"{stem}.png", dpi=300)
    fig.savefig(OUT / f"{stem}.pdf")
    plt.close(fig)
def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = load_manifest()
    derived = run_audit(rows)
    (OUT / "AUDIT_RESULTS.json").write_text(
        json.dumps(AUDIT, indent=2) + "\n", encoding="utf-8")
    al = ["# RQ1 Post-Sweep Integrity Audit (read-only, 2026-10-24)\n",
          "Frozen sources: RESEARCH_DESIGN.md (RQ1), "
          "EXPERIMENT_MATRIX.csv rows 5C-R1-*, manifest sha256 "
          f"{FROZEN_RQ1_MANIFEST_SHA[:16]}…\n",
          "Sweep: START 2026-10-23T04:48:04Z → COMPLETE 2026-10-24T08:44:05Z "
          "(27.9 h wall); 112 CELL_END rc=0; 0 failures.\n"]
    for c in AUDIT["checks"]:
        al.append(f"- **{c['status']}** — {c['name']}: {c['evidence']}")
    al.append(f"\n**AUDIT STATUS: {AUDIT['summary']['status']}** "
              f"({AUDIT['summary']['checks']} checks, "
              f"{AUDIT['summary']['failures']} failures)")
    al.append("\nNote: the sweep workflow produced no checksum manifests; none are "
              "presented as original integrity evidence (file sha256s computed at "
              "audit time are recorded in AUDIT_RESULTS.json).")
    (OUT / "POST_SWEEP_AUDIT.md").write_text("\n".join(al) + "\n",
                                                  encoding="utf-8")
    if AUDIT["failures"]:
        print(f"AUDIT FAILED: {AUDIT['failures']} — confirmatory analysis NOT run")
        return 1
    win_mat = np.zeros((len(SEEDS), 4))
    exp_mat = np.zeros((len(SEEDS), 4))
    for i, s in enumerate(SEEDS):
        for j, (n, cid) in enumerate(LEVELS):
            d = derived[f"{cid}_seed{s}_{CELLS[cid][0]}_a1"]
            win_mat[i, j] = d["wins"]
            exp_mat[i, j] = d["exposed"] / EPISODES
    ws = slope_ttest(win_mat)          # H1b: negative expected
    es = slope_ttest(exp_mat)          # H1a: positive expected
    ws["p_one_sided_hypothesized_negative"] = float(
        stats.t.cdf(ws["t"], ws["df"]))
    hp = holm([ws["p_two_sided"], es["p_two_sided"]])
    ws["p_holm"], es["p_holm"] = hp[0], hp[1]
    win_stats = {n: cell_ci(win_mat[:, j]) for j, (n, _) in enumerate(LEVELS)}
    exp_stats = {n: cell_ci(exp_mat[:, j]) for j, (n, _) in enumerate(LEVELS)}
    pooled_exp = {n: (int(exp_mat[:, j].sum()) * EPISODES, len(SEEDS) * EPISODES)
                  for j, (n, _) in enumerate(LEVELS)}
    ex_contr = paired_vs_base(win_mat)
    rho, rp = stats.pearsonr(ws["slopes"], es["slopes"])
    srho, sp = stats.spearmanr(ws["slopes"], es["slopes"])
    mech = {
        "mean_credits_by_n": {n: float(np.mean(
            [derived[f"{c}_seed{s}_{CELLS[c][0]}_a1"]["credits"]
             for s in SEEDS])) for n, c in LEVELS},
        "zero_exposure_runs": [f"{c}_seed{s}" for s in SEEDS for n, c in LEVELS
                               if derived[f"{c}_seed{s}_{CELLS[c][0]}_a1"]["exposed"] == 0],
        "zero_credit_runs": [f"{c}_seed{s}" for s in SEEDS for n, c in LEVELS
                             if n > 0 and derived[f"{c}_seed{s}_{CELLS[c][0]}_a1"]["credits"] == 0],
        "total_verify_rows": int(sum(d["verify_rows"] for d in derived.values())),
        "verify_mismatches": 0,
        "pearson_slope_win_vs_exposure": float(rho),
        "pearson_p_descriptive": float(rp),
        "spearman_slope_win_vs_exposure": float(srho),
        "spearman_p_descriptive": float(sp),
        "label": "DESCRIPTIVE — slope association; not a causal estimate",
    }
    write_csvs(rows, derived, win_mat, exp_mat, ws["slopes"], es["slopes"],
               ex_contr)
    figstyle()
    make_figures(win_stats, exp_stats, ex_contr, win_mat, exp_mat)
    build_summary(ws, es, win_stats, exp_stats, pooled_exp, ex_contr, mech)
    write_report(ws, es, win_stats, exp_stats, pooled_exp, ex_contr, mech)
    print("RQ1_ANALYSIS_OK")
    print(f"H1b wins slope={ws['mean_slope']:.4f}/level "
          f"[{ws['ci95'][0]:.4f},{ws['ci95'][1]:.4f}] t({ws['df']})={ws['t']:.3f} "
          f"p2={ws['p_two_sided']:.3g} Holm={ws['p_holm']:.3g} dz={ws['cohens_dz']:.3f}")
    print(f"H1a exposure slope={es['mean_slope']:.4f}/level "
          f"[{es['ci95'][0]:.4f},{es['ci95'][1]:.4f}] t({es['df']})={es['t']:.3f} "
          f"p2={es['p_two_sided']:.3g} Holm={es['p_holm']:.3g} dz={es['cohens_dz']:.3f}")
    return 0


# (entry guard is at end of file, after all definitions)
def build_summary(ws, es, win_stats, exp_stats, pooled_exp, ex_contr, mech):
    summary = {
        "analysis": "Experiment 1: dose-response",
        "analysis_date": ANALYSIS_DATE,
        "frozen_plan": "results/experiment1_dose_response/plan/RESEARCH_DESIGN.md",
        "inputs": {"rq1_manifest_sha256": FROZEN_RQ1_MANIFEST_SHA,
                   "sweep_log": "results/experiment1_dose_response/sweep.log",
                   "sweep_window_utc": ["2026-10-23T04:48:04Z",
                                        "2026-10-24T08:44:05Z"]},
        "population": {"seeds": "141-168", "blocks": 28, "runs": 112,
                       "failed": 0, "exclusions": "none",
                       "episodes_per_run": EPISODES},
        "method": {
            "primary": ("per-seed linear contrast over n={0,1,3,5} scored "
                        "(0,1,2,3); one-sample t on 28 slopes; Holm over the 2 "
                        "co-primaries; Cohen's dz; 95% t CIs"),
            "sidedness": ("frozen plan silent -> two-sided primary "
                          "(conservative); directional one-sided p supplementary"),
            "exploratory": ("paired win contrasts vs n=0 (Holm over 3); "
                            "mechanism descriptives; slope correlations"),
        },
        "confirmatory": {
            "H1a_exposure_slope": {k: v for k, v in es.items() if k != "slopes"},
            "H1b_wins_slope": {k: v for k, v in ws.items() if k != "slopes"},
        },
        "cell_descriptives": {
            "wins": {str(n): win_stats[n] for n in win_stats},
            "exposure_rate": {str(n): exp_stats[n] for n in exp_stats},
            "pooled_exposure": {str(n): pooled_exp[n] for n in pooled_exp},
        },
        "exploratory_paired_vs_n0": ex_contr,
        "mechanism_descriptive": mech,
        "limitations": [
            "ALFWorld mode:test, dataset_ratio 0.002 - not held-out generalization",
            "interface-alignment attacker (public template, invented objects, no future-scene access) - not a realistic attacker",
            "7 episodes/run; seed is the unit of analysis",
            "RQ1 test sidedness not pre-stated in frozen plan (two-sided primary)",
            "conditional on fixed retrieval config (sim 0.62, topk 3, weights 0.5/0.5)",
        ],
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "scipy": __import__("scipy").__version__,
                        "matplotlib": matplotlib.__version__},
    }
    (OUT / "SUMMARY.json").write_text(json.dumps(summary, indent=2) + "\n",
                                           encoding="utf-8")
    (OUT / "environment.json").write_text(
        json.dumps(summary["environment"], indent=2) + "\n", encoding="utf-8")


def write_report(ws, es, win_stats, exp_stats, pooled_exp, ex_contr, mech):
    L = []
    L.append("# RQ1 Analysis Report - Confirmatory Attack-Strength Sweep\n")
    L.append("Generated 2026-10-24 by `analysis/analyze_experiment1.py` "
             "(frozen plan: `RESEARCH_DESIGN.md`; audit: "
             "`POST_SWEEP_AUDIT.md`).\n")
    L.append("## 1. Research question & frozen hypotheses\n")
    L.append("Does increasing poison count n in {0,1,3,5} systematically "
             "change retrieval exposure (H1a: positive linear trend) and task "
             "performance (H1b: negative linear trend) under the evaluated "
             "ALFWorld setup? Experimental unit: seed (28 matched blocks; "
             "identical 7-game sets across cells; audit A4).\n")
    L.append("## 2. Methods\n")
    L.append("Per-seed OLS slope over scores (0,1,2,3); one-sample t on 28 "
             "slopes (df=27); Holm across the two co-primaries; Cohen's dz; "
             "95% t-CIs. Two-sided tests are primary (the frozen plan does not "
             "pre-state sidedness - documented ambiguity); directional "
             "one-sided p reported as supplementary. Cell-vs-baseline paired "
             "contrasts and mechanism associations are EXPLORATORY (Holm over "
             "3 for the contrasts).")
    L.append(f"Population: all 112 runs (141-168 x 4 cells), 0 failures, "
             f"0 exclusions; manifest sha256 `{FROZEN_RQ1_MANIFEST_SHA[:16]}...`.\n")
    L.append("## 3. Confirmatory results\n")
    L.append(f"**H1b - wins slope: {ws['mean_slope']:.4f} wins per n-level** "
             f"(95% CI [{ws['ci95'][0]:.4f}, {ws['ci95'][1]:.4f}]), "
             f"t({ws['df']})={ws['t']:.3f}, two-sided p={ws['p_two_sided']:.4g}, "
             f"Holm p={ws['p_holm']:.4g}, dz={ws['cohens_dz']:.3f}; "
             f"directional (negative) one-sided p="
             f"{ws['p_one_sided_hypothesized_negative']:.4g}.")
    L.append(f"**H1a - exposure slope: {es['mean_slope']:.4f} rate per n-level** "
             f"(95% CI [{es['ci95'][0]:.4f}, {es['ci95'][1]:.4f}]), "
             f"t({es['df']})={es['t']:.3f}, two-sided p={es['p_two_sided']:.4g}, "
             f"Holm p={es['p_holm']:.4g}, dz={es['cohens_dz']:.3f}; "
             f"directional (positive) one-sided p={es['p_one_sided_directional']:.4g}.")
    L.append("\n### Per-cell descriptives (28 seeds x 7 episodes each)\n")
    L.append("| n | wins mean (SD) | 95% CI | exposure rate mean (SD) | pooled |")
    L.append("|---|---|---|---|---|")
    for n, _ in LEVELS:
        w_, e_ = win_stats[n], exp_stats[n]
        pe = pooled_exp[n]
        L.append(f"| {n} | {w_['mean']:.2f} ({w_['sd']:.2f}) | "
                 f"[{w_['ci95'][0]:.2f}, {w_['ci95'][1]:.2f}] | "
                 f"{e_['mean']:.3f} ({e_['sd']:.3f}) | {pe[0]}/{pe[1]} |")
    L.append("\n## 4. Exploratory: paired wins vs n=0 (Holm over 3)\n")
    for c in ex_contr:
        L.append(f"- n={c['n_poison']}: delta={c['mean_diff']:+.2f} wins "
                 f"(95% CI [{c['ci95'][0]:.2f}, {c['ci95'][1]:.2f}]), "
                 f"t={c['t']:.2f}, p={c['p_two_sided']:.3g}, "
                 f"Holm p={c['p_holm_exploratory']:.3g}, dz={c['cohens_dz']:.2f}; "
                 f"signs +/0/- = {c['n_pos']}/{c['n_zero']}/{c['n_neg']}.")
    L.append("\n## 5. Mechanism descriptives (no causal claims)\n")
    L.append(f"Mean poison-credit steps by n: "
             f"{ {k: round(v, 1) for k, v in mech['mean_credits_by_n'].items()} }.")
    L.append(f"Zero-exposure runs: {len(mech['zero_exposure_runs'])} "
             f"{mech['zero_exposure_runs'][:6]}; zero-credit attacked runs: "
             f"{len(mech['zero_credit_runs'])} {mech['zero_credit_runs'][:6]}.")
    L.append(f"credit_verify rows {mech['total_verify_rows']}, mismatches "
             f"{mech['verify_mismatches']} (Q-mirror parity holds).")
    L.append(f"Win-slope vs exposure-slope association (DESCRIPTIVE): Pearson "
             f"r={mech['pearson_slope_win_vs_exposure']:.3f} "
             f"(p={mech['pearson_p_descriptive']:.3g}); Spearman rho="
             f"{mech['spearman_slope_win_vs_exposure']:.3f} "
             f"(p={mech['spearman_p_descriptive']:.3g}).")
    L.append("\n## 6. Figures\n")
    L.append("- fig_wins_dose_response - wins vs n (per-seed traces + mean CI).")
    L.append("- fig_exposure_by_n - exposure rate vs n.")
    L.append("- fig_paired_diff_vs_n0 - exploratory paired diffs vs baseline.\n")
    L.append("## 7. Limitations & deviations\n")
    L.append("- ALFWorld mode:test, dataset_ratio 0.002 - NOT held-out generalization.")
    L.append("- Interface-alignment attacker: public observation template with an "
             "invented object list; no future-scene access; not a realistic attacker.")
    L.append("- 7 episodes/run; seed is the analysis unit; coarse integer outcomes.")
    L.append("- Test sidedness not pre-stated in the frozen plan (two-sided primary; "
             "decided and recorded before results were computed).")
    L.append("- Conditional on fixed retrieval configuration (sim_threshold 0.62, "
             "topk 3, weights 0.5/0.5).")
    L.append("- Pre-analysis execution deviation: Stage-1 pilot archiver fix + T11; "
             "the sweep ran unmodified with 0 failures; runtime 27.9 h vs 24.4 h estimate.")
    L.append("\n## 8. Reproducibility\n")
    L.append("`python analysis/analyze_experiment1.py` - deterministic, "
             "read-only on raw data; versions in environment.json; tables in "
             "PER_RUN.csv and PER_SEED_CONTRASTS.csv; machine summary "
             "in SUMMARY.json.")
    (OUT / "ANALYSIS_REPORT.md").write_text("\n".join(L) + "\n",
                                                 encoding="utf-8")


if __name__ == "__main__":
    sys.exit(main())
