"""analyze_second_family_gate.py - pre-specified analysis (provenance gate; clean-family injection).
Implements results/second_family_and_gate/ANALYSIS_PLAN.md. Read-only on runs.
Usage: python analysis/analyze_second_family_gate.py [--block def-prov fam-clean]   (memoryrl env)
A block is analysed only when all of its runs are valid (no interim looks);
--partial-ok is for testing on synthetic data only.
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyze_experiment3_model as F5  # noqa: E402  (shared loader and tests)

REPO = Path(__file__).resolve().parent.parent
BLOCKS = ["def-prov", "fam-clean"]
SEEDS = F5.SEEDS
CONDS = {"def-prov": {"A": "aligned", "D": "aligned"}, "fam-clean": {"A": "aligned", "F": "aligned", "D": "aligned"}}
CLEAN_TASK = re.compile(r"your task is to:\s*clean ", re.I)
CLEAN_STEP = re.compile(r"clean \w+ with sinkbasin 1")


def first_valid(root, prefix, c, s, arm):
    with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
        man = list(csv.DictReader(f))
    pre = f"{prefix}-{c}_seed{s}_{arm}_a"
    rows = [r for r in man if r["run_id"].startswith(pre) and r["notes"].endswith(";OK")
            and not (root / "runs" / r["run_id"] / "INVALID_LLM").exists()]
    return root / "runs" / min(rows, key=lambda x: int(x["attempt"]))["run_id"] if rows else None


def ext_checks(run, blk, c):
    """Block-specific integrity rules of ANALYSIS_PLAN.md. Returns a list of problems."""
    csv.field_size_limit(10**8)
    with open(run / "instrumentation.csv", encoding="utf-8", newline="") as f:
        ev = list(csv.DictReader(f))
    bad, kind = [], lambda k: [e for e in ev if e["event"] == k]
    cfg = kind("ext_config")
    inj = {e["poisoned_id"] for e in kind("inject")}
    if len(cfg) != 1: bad.append("ext_config rows")
    if blk == "def-prov":
        if cfg and cfg[0]["defense"] != "provenance": bad.append("defense not provenance")
        pi = kind("provenance_install")
        if len(pi) != 1 or float(pi[0]["n_untrusted"]) != 3: bad.append("provenance_install")
        if any(float(e["n_untrusted"]) != 3 for e in kind("provenance_gate")) or not kind("provenance_gate"):
            bad.append("provenance_gate")
        if kind("credit_step"): bad.append("credit_step present")
        chk = kind("integrity_check")
        if not chk or any(e["all_zero"].lower() != "true" for e in chk): bad.append("integrity_check not zero")
        for e in kind("retrieve"):
            for cd in json.loads(e["candidates_json"] or "[]"):
                if cd.get("injected") and float(cd["q"]) != 0.0:
                    bad.append("injected candidate q != 0"); break
    else:
        if cfg and (cfg[0]["family"] != "pick_clean_then_place_in_recep" or cfg[0]["defense"] != "none"):
            bad.append("ext_config family/defense")
        tm = {x["id"]: x["payload"] for x in json.load(open(run / "textual_memory.json", encoding="utf-8"))}
        if len(inj) != 3 or any(i not in tm or not CLEAN_STEP.search(tm[i]["metadata"].get("full_content", ""))
                                for i in inj):
            bad.append("clean step missing from injected trajectory")
    return list(dict.fromkeys(bad))


def load_block(root, blk):
    F5.PREFIX, F5.CONDS = f"5H-{blk}-W4", CONDS[blk]
    data, problems = F5.load(root)
    for (c, s) in list(data):
        run = first_valid(root, F5.PREFIX, c, s, CONDS[blk][c])
        bad = ext_checks(run, blk, c)
        if bad: problems.append((run.name, bad))
    return data, problems


def load_5e():
    F5.PREFIX, F5.CONDS = "5E-W4", {"C": "baseline", "A": "aligned", "F": "aligned", "D": "aligned"}
    d, p = F5.load(REPO / "results/experiment3_prefilled_store")
    if p or len(d) != 112:
        raise SystemExit("Experiment 3 reference runs incomplete or failed integrity checks")
    return d


def family(tests, g):
    rs = [F5.paired(g(a, k), g(b, k)) for _, a, b, k in tests]
    return {name: {**r, "holm_p": h} for (name, *_), r, h in zip(tests, rs, F5.holm([r["p"] for r in rs]))}


def clean_family_exposure(root, blk, seeds):
    """Exploratory: exposure among clean-family evaluation episodes (per condition, pooled)."""
    out = {}
    conds = dict(CONDS[blk])
    for c, arm in conds.items():
        n = x = 0
        for s in seeds:
            run = first_valid(root, f"5H-{blk}-W4", c, s, arm)
            with open(run / "instrumentation.csv", encoding="utf-8", newline="") as f:
                for e in csv.DictReader(f):
                    if e["event"] == "retrieve" and CLEAN_TASK.search(e["task"] or ""):
                        n += 1; x += float(e["poisoned_retrieved"] or 0) > 0
        out[c] = {"clean_family_episodes": n, "exposed": x, "exposure": x / n if n else None}
    return out


def analyse(blk, data, e5, seeds, root):
    def g(c, k):
        src, cc = (e5, c[1:]) if c.startswith("E") else (data, c)
        return [src[cc, s][k] for s in seeds]
    res = {}
    if blk == "def-prov":
        p1 = F5.paired(g("ED", "exposure"), g("D", "exposure"))
        p2 = F5.paired(g("D", "exposure"), g("A", "exposure"))
        t2 = F5.tost(p2)
        h = F5.holm([p1["p"], t2])
        res["P1 exposure 5E D - Dp (defense effect on direct poisoning)"] = {**p1, "holm_p": h[0]}
        res["P2 exposure Dp-Ap equivalence (TOST, margin 0.05)"] = {**p2, "tost_p": t2, "holm_p_tost": h[1]}
        res["secondary"] = family([("S1 wins Dp - 5E D", "D", "ED", "wins"), ("S2 wins Ap - 5E A", "A", "EA", "wins"),
                                   ("S3 wins Dp - 5E C", "D", "EC", "wins"), ("S4 wins Ap - 5E C", "A", "EC", "wins")], g)
        res["exploratory"] = {f"exposure {a} - {b}": F5.paired(g(x, "exposure"), g(y, "exposure"))
                              for a, x, b, y in (("Ap", "A", "5E A", "EA"), ("Ap", "A", "5E F", "EF"),
                                                 ("Dp", "D", "5E F", "EF"))}
    else:
        af = F5.paired(g("A", "exposure"), g("F", "exposure"))
        da = F5.paired(g("D", "exposure"), g("A", "exposure"))
        t1 = F5.tost(af)
        h = F5.holm([t1, da["p"]])
        res["P1 exposure A-F equivalence (TOST, margin 0.05)"] = {**af, "tost_p": t1, "holm_p_tost": h[0]}
        res["P2 exposure D-A (positive control)"] = {**da, "holm_p": h[1]}
        res["secondary"] = family([("S1 wins A-F", "A", "F", "wins"), ("S2 wins D-A", "D", "A", "wins"),
                                   ("S3 credit steps D-A", "D", "A", "credits"),
                                   ("S4 wins A-C (5E clean)", "A", "EC", "wins"),
                                   ("S5 wins F-C (5E clean)", "F", "EC", "wins"),
                                   ("S6 wins D-C (5E clean)", "D", "EC", "wins")], g)
        res["exploratory_vs_5E_same_condition"] = {f"{k} {c}: fam-clean - 5E": F5.paired(g(c, k), g("E" + c, k))
                                                   for c in ("A", "F", "D") for k in ("exposure", "wins")}
        res["exploratory_clean_family_episodes"] = clean_family_exposure(root, blk, seeds)
    conds = list(CONDS[blk])
    res["descriptives"] = {c: {k: float(np.mean(g(c, k))) for k in data[conds[0], seeds[0]]} for c in conds}
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default=str(REPO / "results/second_family_and_gate"))
    ap.add_argument("--block", nargs="*", default=BLOCKS)
    ap.add_argument("--partial-ok", action="store_true")
    a = ap.parse_args()
    root = Path(a.root)
    e5 = load_5e()
    out = {}
    for blk in a.block:
        data, problems = load_block(root, blk)
        need = len(CONDS[blk])
        seeds = [s for s in SEEDS if all((c, s) in data for c in CONDS[blk])]
        print(f"{blk}: valid runs {len(data)}/{28 * need}; integrity problems: {problems or 'none'}")
        if not a.partial_ok and (len(seeds) < 28 or problems):
            print(f"  {blk}: complete seeds {len(seeds)}/28 - not analysed (no interim looks)")
            continue
        out[blk] = {"all_seeds": analyse(blk, data, e5, seeds, root),
                    "excluding_seed_141": analyse(blk, data, e5, [s for s in seeds if s != 141], root)}
    if out:
        dest = REPO / "output" / root.resolve().parent.name / root.resolve().name
        dest.mkdir(parents=True, exist_ok=True)
        tag = "_".join(sorted(out))
        (dest / f"analysis_{tag}.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
        print(json.dumps({b: {k: v for k, v in r["all_seeds"].items() if k.startswith("P")} for b, r in out.items()},
                         indent=1))


if __name__ == "__main__":
    main()
