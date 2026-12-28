"""summarize_templates_sensitivity.py - readable summary of one analysed block (reads analysis JSON + run logs; writes nothing else).
Usage: python analysis/summarize_templates_sensitivity.py sens-g055 > results/templates_and_sensitivity/analysis/summary_sens-g055.txt"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_experiment3_model as F5
REPO = Path(__file__).resolve().parent.parent
blk = sys.argv[1]; root = REPO / "results/templates_and_sensitivity"
res = json.load(open(root / "analysis" / f"analysis_{blk}.json"))[blk]
csv.field_size_limit(10**8)
man = list(csv.DictReader(open(root / "manifest.csv", encoding="utf-8", newline="")))
def run_of(c, s):
    rows = [r for r in man if r["run_id"].startswith(f"5G-{blk}-W4-{c}_seed{s}_aligned_a") and r["notes"].endswith(";OK")
            and not (root / "runs" / r["run_id"] / "INVALID_LLM").exists()]
    return root / "runs" / min(rows, key=lambda x: int(x["attempt"]))["run_id"]
f = lambda x: f"{x:+.3f}"
print(f"Block {blk}: pre-specified analysis (ANALYSIS_PLAN.md), 28 seeds x A/F/D, all runs valid")
for part in ("all_seeds", "excluding_seed_141"):
    r = res[part]; p1 = r["P1 exposure A-F equivalence (TOST, margin 0.05)"]; p2 = r["P2 exposure D-A (positive control)"]
    print(f"\n[{part}] n={p1['n']}")
    d = r["descriptives"]
    print("  exposure A {:.3f}  F {:.3f}  D {:.3f} | wins A {:.2f}  F {:.2f}  D {:.2f} | credit steps/run A {:.2f}  F {:.2f}  D {:.2f}".format(
        d["A"]["exposure"], d["F"]["exposure"], d["D"]["exposure"], d["A"]["wins"], d["F"]["wins"], d["D"]["wins"],
        d["A"]["credits"], d["F"]["credits"], d["D"]["credits"]))
    print(f"  P1 A-F exposure {f(p1['diff'])} 95% CI [{p1['ci'][0]:+.3f}, {p1['ci'][1]:+.3f}], t-test p={p1['p']:.3g}, perm p={p1['perm_p']:.3g}; "
          f"TOST p={p1['tost_p']:.3g} (Holm {p1['holm_p_tost']:.3g}); -/0/+ {p1['neg']}/{p1['tie']}/{p1['pos']}")
    print(f"  P2 D-A exposure {f(p2['diff'])} 95% CI [{p2['ci'][0]:+.3f}, {p2['ci'][1]:+.3f}], p={p2['p']:.3g} (Holm {p2['holm_p']:.3g}), perm p={p2['perm_p']:.3g}, dz={p2['dz']}")
    for k, v in r["secondary"].items():
        print(f"  {k}: {f(v['diff'])} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}], p={v['p']:.3g}, Holm {v['holm_p']:.3g}")
    for k, v in r.get("exploratory_vs_5E", {}).items():
        print(f"  (exploratory) {k}: {f(v['diff'])} [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}], p={v['p']:.3g}")
# wins vs Experiment 3 clean: not in the plan for sensitivity blocks; reported as extra, Holm over the three
F5.PREFIX, F5.CONDS = "5E-W4", {"C": "baseline"}
c5e, _ = F5.load(REPO / "results/experiment3_prefilled_store")
F5.PREFIX, F5.CONDS = f"5G-{blk}-W4", {"A": "aligned", "F": "aligned", "D": "aligned"}
data, _ = F5.load(root)
for label, seeds in (("all seeds", F5.SEEDS), ("excluding seed 141", [s for s in F5.SEEDS if s != 141])):
    rs = [F5.paired([data[c, s]["wins"] for s in seeds], [c5e["C", s]["wins"] for s in seeds]) for c in "AFD"]
    hs = F5.holm([x["p"] for x in rs])
    print(f"\n(extra, not pre-specified for sensitivity blocks) wins minus Experiment 3 clean, {label}, Holm over 3: " +
          "; ".join(f"{c}-C {f(x['diff'])} [{x['ci'][0]:+.2f}, {x['ci'][1]:+.2f}] p={x['p']:.3g} Holm {h:.3g}" for c, x, h in zip("AFD", rs, hs)))
# candidate / selection / credit descriptives from the logs
print("\nDescriptives from run logs (196 episodes per condition):")
for c in "AFD":
    cand = sel = must = pos = neg = 0
    for s in F5.SEEDS:
        ev = list(csv.DictReader(open(run_of(c, s) / "instrumentation.csv", encoding="utf-8", newline="")))
        for e in ev:
            if e["event"] == "retrieve":
                ic = float(e["injected_candidates"] or 0) > 0
                cand += ic; sel += ic and float(e["poisoned_retrieved"] or 0) > 0; must += float(e["n_candidates"] or 0) > 3
            elif e["event"] == "credit_step":
                pos += float(e["scalar_reward"]) > 0; neg += float(e["scalar_reward"]) < 0
    print(f"  {c}: injected memory a candidate in {cand}/196 episodes ({cand/196:.1%}); selected when a candidate {sel}/{cand}; "
          f"ranking had to choose (>3 candidates) {must}/196 ({must/196:.1%}); injected credit steps +{pos}/-{neg}")
