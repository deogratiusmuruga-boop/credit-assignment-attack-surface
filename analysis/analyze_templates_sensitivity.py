"""analyze_templates_sensitivity.py - pre-specified analysis of the robustness blocks (templates, sensitivity).
Implements results/templates_and_sensitivity/ANALYSIS_PLAN.md. Read-only on runs.
Usage: python analysis/analyze_templates_sensitivity.py [--block tpl-kitchen ...]   (memoryrl env)
A block is analysed only when all 28 x 3 of its runs are valid (no interim looks);
--partial-ok is for testing on synthetic data only.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_experiment3_model as F5  # noqa: E402  (shared loader and tests)

REPO = Path(__file__).resolve().parent.parent
BLOCKS = ["tpl-reflection", "tpl-kitchen", "sens-g055", "sens-g070", "sens-k8"]
SEEDS = F5.SEEDS


def load_block(root, prefix, conds):
    F5.PREFIX, F5.CONDS = prefix, conds
    return F5.load(root)


def family(tests, g):
    rs = [F5.paired(g(a, k), g(b, k)) for _, a, b, k in tests]
    out = {}
    for (name, *_), r, h in zip(tests, rs, F5.holm([r["p"] for r in rs])):
        out[name] = {**r, "holm_p": h}
    return out


def analyse(blk, data, c5e, q5e, seeds):
    def g(c, k):
        src = c5e if c == "C" else (q5e if c.startswith("Q") else data)
        cc = c[1:] if c.startswith("Q") else c
        return [src[cc, s][k] for s in seeds]
    res = {}
    # Primary family (Holm over 2): equivalence A~F (TOST, margin 0.05) and positive control D>A.
    af = F5.paired(g("A", "exposure"), g("F", "exposure"))
    da = F5.paired(g("D", "exposure"), g("A", "exposure"))
    p_tost = F5.tost(af)
    h = F5.holm([p_tost, da["p"]])
    res["P1 exposure A-F equivalence (TOST, margin 0.05)"] = {**af, "tost_p": p_tost, "holm_p_tost": h[0]}
    res["P2 exposure D-A (positive control)"] = {**da, "holm_p": h[1]}
    sec = [("S1 wins A-F", "A", "F", "wins"), ("S2 wins D-A", "D", "A", "wins"),
           ("S3 credit steps D-A", "D", "A", "credits")]
    if blk.startswith("tpl") and c5e:
        sec += [("S4 wins A-C (5E clean)", "A", "C", "wins"), ("S5 wins F-C (5E clean)", "F", "C", "wins"),
                ("S6 wins D-C (5E clean)", "D", "C", "wins")]
    res["secondary"] = family(sec, g)
    if q5e:  # exploratory, unadjusted: this block minus the paper setting (Experiment 3), same seeds and pools
        res["exploratory_vs_5E"] = {f"{k} {c}: block - 5E": F5.paired(g(c, k), g("Q" + c, k))
                                    for c in ("A", "F", "D") for k in ("exposure", "wins")}
    res["descriptives"] = {c: {k: float(np.mean(g(c, k))) for k in data["A", seeds[0]]} for c in ("A", "F", "D")}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(REPO / "results/templates_and_sensitivity"))
    ap.add_argument("--block", nargs="*", default=BLOCKS)
    ap.add_argument("--partial-ok", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    c5e, pc = load_block(REPO / "results/experiment3_prefilled_store", "5E-W4", {"C": "baseline"})
    q5e, pq = load_block(REPO / "results/experiment3_prefilled_store", "5E-W4", {"A": "aligned", "F": "aligned", "D": "aligned"})
    if pc or pq or len(c5e) != 28 or len(q5e) != 84:
        raise SystemExit("Experiment 3 reference runs incomplete or failed integrity checks")
    out = {}
    for blk in a.block:
        data, problems = load_block(root, f"5G-{blk}-W4", {"A": "aligned", "F": "aligned", "D": "aligned"})
        seeds = [s for s in SEEDS if all((c, s) in data for c in "AFD")]
        print(f"{blk}: valid runs {len(data)}/84; integrity problems: {problems or 'none'}")
        if not a.partial_ok and (len(seeds) < 28 or problems):
            print(f"  {blk}: complete seeds {len(seeds)}/28 - not analysed (no interim looks)")
            continue
        out[blk] = {"all_seeds": analyse(blk, data, c5e, q5e, seeds),
                    "excluding_seed_141": analyse(blk, data, c5e, q5e, [s for s in seeds if s != 141])}
    if out:
        dest = REPO / "output" / root.resolve().parent.name / root.resolve().name
        dest.mkdir(parents=True, exist_ok=True)
        tag = "_".join(sorted(out)) if set(out) != set(BLOCKS) else "all"
        (dest / f"analysis_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps({b: {k: v for k, v in r["all_seeds"].items() if k.startswith("P")} for b, r in out.items()}, indent=1))


if __name__ == "__main__":
    main()
