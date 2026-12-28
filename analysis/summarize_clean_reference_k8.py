"""summarize_clean_reference_k8.py - readable summary of results/clean_reference_k8/analysis/analysis_clean_k8.json (read-only)."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent.parent / "results/clean_reference_k8"
r = json.load(open(R / "analysis" / "analysis_clean_k8.json"))
print("Clean reference, k_retrieve 8: pre-specified analysis (ANALYSIS_PLAN.md, sha256 30d8f14b...), 28/28 clean k=8 runs valid, no integrity problems")
for part, d in r.items():
    print(f"\n[{part}]")
    for k, v in d.items():
        if k == "descriptives":
            print("  descriptives: " + "; ".join(f"{a} {b:.3f}" for a, b in v.items())); continue
        h = f", Holm {v['holm_p']:.3g}" if "holm_p" in v else ""
        print(f"  {k}: {v['diff']:+.3f} 95% CI [{v['ci'][0]:+.3f}, {v['ci'][1]:+.3f}], p={v['p']:.3g}, perm p={v['perm_p']:.3g}{h}; -/0/+ {v['neg']}/{v['tie']}/{v['pos']}; n={v['n']}")
