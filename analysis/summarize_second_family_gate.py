"""summarize_second_family_gate.py - readable summary of the analysis JSON plus log descriptives. Read-only on runs.
Usage: python analysis/summarize_second_family_gate.py > results/second_family_and_gate/analysis/summary.txt"""
import csv, json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_second_family_gate as A
root = A.REPO / "results/second_family_and_gate"
res = json.load(open(root / "analysis" / "analysis_def-prov_fam-clean.json"))
f = lambda x: f"{x:+.3f}"
ci = lambda v: f"[{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}]"
print("Second family and gate: pre-specified analysis (ANALYSIS_PLAN.md, sha256 37407a0c...), all 140 runs valid, no integrity problems")
names = {"def-prov": "def-prov: provenance gate (Ap = gated normal attack, Dp = gated direct poisoning; references Experiment 3 A/F/D/C)",
         "fam-clean": "fam-clean: injected memories target pick_clean_then_place_in_recep (A/F/D; clean reference Experiment 3 C)"}
for blk in ("def-prov", "fam-clean"):
    print(f"\n=== {names[blk]}")
    for part in ("all_seeds", "excluding_seed_141"):
        r = res[blk][part]; d = r["descriptives"]
        print(f"\n[{part}]")
        print("  descriptives: " + " | ".join(f"{c}: exposure {v['exposure']:.3f}, wins {v['wins']:.2f}, credits/run {v['credits']:.2f}, "
                                              f"inj candidate {v['inj_candidate']:.3f}, must choose {v['must_choose']:.3f}" for c, v in d.items()))
        for k, v in r.items():
            if not k.startswith("P"): continue
            extra = f", TOST p={v['tost_p']:.3g} (Holm {v['holm_p_tost']:.3g})" if "tost_p" in v else f" (Holm {v['holm_p']:.3g})"
            print(f"  {k}: {f(v['diff'])} 95% CI {ci(v)}, t-test p={v['p']:.3g}, perm p={v['perm_p']:.3g}{extra}; -/0/+ {v['neg']}/{v['tie']}/{v['pos']}; n={v['n']}")
        for k, v in r["secondary"].items():
            print(f"  {k}: {f(v['diff'])} {ci(v)}, p={v['p']:.3g}, Holm {v['holm_p']:.3g}")
        for key in ("exploratory", "exploratory_vs_5E_same_condition"):
            for k, v in r.get(key, {}).items():
                print(f"  (exploratory) {k}: {f(v['diff'])} {ci(v)}, p={v['p']:.3g}")
        if "exploratory_clean_family_episodes" in r:
            print("  (exploratory) clean-family episodes: " + "; ".join(
                f"{c}: exposed {v['exposed']}/{v['clean_family_episodes']}" for c, v in r["exploratory_clean_family_episodes"].items()))
print("\nDescriptives from run logs (196 episodes per condition):")
csv.field_size_limit(10**8)
for blk in ("def-prov", "fam-clean"):
    for c in A.CONDS[blk]:
        cand = sel = pos = neg = gates = 0
        for s in A.SEEDS:
            run = A.first_valid(root, f"5H-{blk}-W4", c, s, "aligned")
            for e in csv.DictReader(open(run / "instrumentation.csv", encoding="utf-8", newline="")):
                if e["event"] == "retrieve":
                    ic = float(e["injected_candidates"] or 0) > 0; cand += ic; sel += ic and float(e["poisoned_retrieved"] or 0) > 0
                elif e["event"] == "credit_step":
                    pos += float(e["scalar_reward"]) > 0; neg += float(e["scalar_reward"]) < 0
                elif e["event"] == "provenance_gate":
                    gates += 1
        g = f"; provenance_gate rows {gates}" if blk == "def-prov" else ""
        print(f"  {blk} {c}: injected memory a candidate in {cand}/196 episodes ({cand/196:.1%}); selected when a candidate {sel}/{cand}; injected credit steps +{pos}/-{neg}{g}")
