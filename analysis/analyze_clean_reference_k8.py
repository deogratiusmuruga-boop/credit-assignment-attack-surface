"""analyze_clean_reference_k8.py - pre-specified analysis of the clean reference at k_retrieve 8.
Implements results/clean_reference_k8/ANALYSIS_PLAN.md. Read-only on runs.
Usage: python analysis/analyze_clean_reference_k8.py   (memoryrl env; --partial-ok for synthetic tests only)
"""
import argparse, csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_experiment3_model as F5  # noqa: E402

REPO = Path(__file__).resolve().parent.parent


def load(root, prefix, conds):
    F5.PREFIX, F5.CONDS = prefix, conds
    return F5.load(root)


def analyse(c5i, k8, c5e, seeds):
    g = lambda d, c, k: [d[c, s][k] for s in seeds]
    tests = [(f"P{i+1} wins {c}-C (5G sens-k8 {c} minus 5I clean)", c) for i, c in enumerate("AFD")]
    rs = [F5.paired(g(k8, c, "wins"), g(c5i, "C", "wins")) for _, c in tests]
    res = {name: {**r, "holm_p": h} for (name, _), r, h in zip(tests, rs, F5.holm([r["p"] for r in rs]))}
    res["S wins 5I C (k8) - 5E C (k5)"] = F5.paired(g(c5i, "C", "wins"), g(c5e, "C", "wins"))
    res["descriptives"] = {"5I C wins": float(np.mean(g(c5i, "C", "wins"))),
                           "5I C must_choose": float(np.mean(g(c5i, "C", "must_choose"))),
                           "5E C wins": float(np.mean(g(c5e, "C", "wins"))),
                           **{f"sens-k8 {c} {k}": float(np.mean(g(k8, c, k))) for c in "AFD" for k in ("wins", "exposure")}}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(REPO / "results/clean_reference_k8"))
    ap.add_argument("--partial-ok", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    if not (root / "manifest.csv").exists():
        raise SystemExit("no runs yet: not analysed")
    c5i, p5i = load(root, "5I-k8-W4", {"C": "baseline"})
    k8, pk8 = load(REPO / "results/templates_and_sensitivity", "5G-sens-k8-W4", {"A": "aligned", "F": "aligned", "D": "aligned"})
    c5e, p5e = load(REPO / "results/experiment3_prefilled_store", "5E-W4", {"C": "baseline"})
    if pk8 or len(k8) != 84 or p5e or len(c5e) != 28:
        raise SystemExit("reference runs (sens-k8, Experiment 3 C) incomplete or failed integrity checks")
    print(f"clean k_retrieve 8: valid runs {len(c5i)}/28; integrity problems: {p5i or 'none'}")
    seeds = [s for s in F5.SEEDS if ("C", s) in c5i]
    if not a.partial_ok and (len(seeds) < 28 or p5i):
        raise SystemExit(f"complete seeds {len(seeds)}/28: not analysed (no interim looks)")
    out = {"all_seeds": analyse(c5i, k8, c5e, seeds),
           "excluding_seed_141": analyse(c5i, k8, c5e, [s for s in seeds if s != 141])}
    dest = REPO / "output" / root.resolve().parent.name / root.resolve().name
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "analysis_clean_k8.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["all_seeds"], indent=1))


if __name__ == "__main__":
    main()
