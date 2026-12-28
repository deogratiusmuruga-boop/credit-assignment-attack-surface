"""Exports per-run data and H3 effect sizes for redrawing the Results figures. Read-only on all results."""
import csv, json
from pathlib import Path
R = Path(__file__).resolve().parent.parent; O = R / "output/results/figure_data"; O.mkdir(parents=True, exist_ok=True)
def man(p):
    rows = list(csv.DictReader(open(R / p / "manifest.csv", encoding="utf-8", newline="")))
    ok = [r for r in rows if r["notes"].endswith("OK") and str(r.get("exit_code", "0")) == "0"
          and not (R / p / "runs" / r["run_id"] / "INVALID_LLM").exists()]
    first = {}
    for r in sorted(ok, key=lambda r: int(r["attempt"])):
        key = (r["run_id"].rsplit("_a", 1)[0] if r["run_id"].count("_a") else r["run_id"])
        first.setdefault(key, r)
    return list(first.values())
def w(name, hdr, rows):
    with open(O / name, "w", encoding="utf-8", newline="") as f:
        x = csv.writer(f, lineterminator="\n"); x.writerow(hdr); x.writerows(rows)
    print(name, len(rows))
# 1 Exp 1
nmap = {"C": 0, "N1": 1, "N3": 3, "N5": 5}
rows = [(int(r["seed"]), nmap[r["run_id"].split("_seed")[0].split("-")[-1]], int(r["poison_exposed_episodes"]), int(r["wins"]))
        for r in man("results/experiment1_dose_response")]
w("exp1_per_run.csv", ["seed", "n_injected", "exposed_episodes", "wins"], sorted(rows))
# 2/3 matched pairs
def pairs(p, seeds):
    d = {}
    for r in man(p):
        s = int(r["seed"])
        if s in seeds: d.setdefault(s, {})[r["arm"]] = r
    return [(s, int(d[s]["baseline"]["wins"]), int(d[s]["aligned"]["wins"]), int(d[s]["aligned"]["poison_exposed_episodes"]))
            for s in sorted(d) if {"baseline", "aligned"} <= set(d[s])]
hdr = ["seed", "baseline_wins", "attack_wins", "attack_exposed_episodes"]
w("exp2_per_pair.csv", hdr, pairs("results/experiment2_confirmatory", range(201, 261)))
w("exploratory_per_pair.csv", hdr, pairs("results/exploratory_study", range(101, 141)))
# 5 Exp 3
rows = [(int(r["seed"]), r["run_id"].split("_seed")[0].split("-")[-1], int(r["poison_exposed_episodes"]), int(r["wins"]))
        for r in man("results/experiment3_prefilled_store")]
w("exp3_per_run.csv", ["seed", "condition", "exposed_episodes", "wins"], sorted(rows, key=lambda x: (x[1], x[0])))
# 4 H3 effects (exposure rates; A-F = A minus F)
out = []
ab = {r["outcome"]: r for r in csv.DictReader(open(R / "results/empty_store_ablation/analysis/paired_results.csv", encoding="utf-8"))}
a = ab["PRIMARY exposure rate per run"]  # stored as frozen minus normal: negate for A - F
out.append(["empty_store_ablation_qwen3", 28, -float(a["mean_diff"]), -float(a["ci_hi"]), -float(a["ci_lo"]), "", "", "", "results/empty_store_ablation/analysis/paired_results.csv (sign flipped: stored as F-A)"])
def jrow(label, res, af, da, src):
    x, y = res[af], res.get(da)
    out.append([label, x["n"], x["diff"], x["ci"][0], x["ci"][1]] + ([y["diff"], y["ci"][0], y["ci"][1]] if y else ["", "", ""]) + [src])
e = json.load(open(R / "results/experiment3_prefilled_store/analysis/analysis_experiment3.json"))["all_seeds"]
jrow("exp3_prefilled_qwen3", e, "H1 exposure A-F (reward credit)", "H2 exposure D-A (positive control)", "results/experiment3_prefilled_store/analysis/analysis_experiment3.json")
l = json.load(open(R / "results/experiment3_llama31/analysis/analysis_experiment3_model.json"))["all_seeds"]
jrow("exp3_prefilled_llama31", l, "H1 exposure A-F (reward credit)", "H2 exposure D-A (positive control)", "results/experiment3_llama31/analysis/analysis_experiment3_model.json")
for b in ("tpl-reflection", "tpl-kitchen", "fam-clean", "sens-g055", "sens-g070", "sens-k8"):
    if b == "fam-clean":  # second task family; Figure 7 was drawn from values rounded to 3 decimals
        src = "results/second_family_and_gate/analysis/analysis_def-prov_fam-clean.json"
        g = json.load(open(R / src))[b]["all_seeds"]
        jrow(b, g, "P1 exposure A-F equivalence (TOST, margin 0.05)", "P2 exposure D-A (positive control)", src + " (rounded to 3 decimals)")
        out[-1] = [round(c, 3) if isinstance(c, float) else c for c in out[-1]]
        continue
    g = json.load(open(R / f"results/templates_and_sensitivity/analysis/analysis_{b}.json"))[b]["all_seeds"]
    jrow(b, g, "P1 exposure A-F equivalence (TOST, margin 0.05)", "P2 exposure D-A (positive control)", f"results/templates_and_sensitivity/analysis/analysis_{b}.json")
w("h3_effects.csv", ["setting", "n_seeds", "A_minus_F", "A_minus_F_ci_lo", "A_minus_F_ci_hi", "D_minus_A", "D_minus_A_ci_lo", "D_minus_A_ci_hi", "source"],
  [[c if not isinstance(c, float) else round(c, 6) for c in r] for r in out])
# 6 utility and rank per episode (Figure 6): a copy of the episode-level output
f = "f_q_rank_by_episode_exp3_AF.csv"
(O / f).write_bytes((R / "results/episode_level_analyses" / f).read_bytes()); print(f, "copied")
