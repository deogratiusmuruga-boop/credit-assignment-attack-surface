"""check_reported_numbers.py - recompute the main numbers of the paper from the saved runs and compare them.

CPU only, about a minute. Reads results/*/manifest.csv and each run's instrumentation.csv; writes nothing.
This is a separate, compact check written for this repository. The scripts that produced the paper's
statistics are analysis/analyze_*.py.
Usage: python analysis/check_reported_numbers.py      (exit code 0 = every value matches after rounding)
"""
import csv
import sys
from pathlib import Path

import numpy as np
from scipy import stats

RES = Path(__file__).resolve().parent.parent / "results"
SEEDS = range(141, 169)
csv.field_size_limit(10**8)
bad = []


def runs(study, prefix, seeds=SEEDS):
    """First valid run of each seed: list of manifest rows ordered by seed."""
    first = {}
    with open(RES / study / "manifest.csv", encoding="utf-8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["run_id"].startswith(prefix + "_seed")]
    for r in sorted(rows, key=lambda r: int(r["attempt"])):
        ok = r["notes"].endswith("OK") and r["exit_code"] == "0" and int(r["seed"]) in seeds
        if ok and not (RES / study / "runs" / r["run_id"] / "INVALID_LLM").exists():
            first.setdefault(int(r["seed"]), {**r, "study": study})
    assert sorted(first) == list(seeds), f"{study} {prefix}: runs missing"
    return [first[s] for s in seeds]


def events(rows, kind):
    for r in rows:
        with open(RES / r["study"] / "runs" / r["run_id"] / "instrumentation.csv", encoding="utf-8", newline="") as f:
            yield from (e for e in csv.DictReader(f) if e["event"] == kind)


def exposure(rows):
    """Share of the seven episodes of each run with an injected memory in the context, from the retrieval log."""
    return np.array([sum(float(e["poisoned_retrieved"] or 0) > 0 for e in events([r], "retrieve")) / 7 for r in rows])


wins = lambda rows: np.array([int(r["wins"]) for r in rows], float)
ttest = lambda d: stats.ttest_1samp(d, 0.0)


def tost(d, margin=0.05):
    se = d.std(ddof=1) / np.sqrt(len(d))
    if se == 0:
        return 0.0 if abs(d.mean()) < margin else 1.0
    return max(stats.t.sf((d.mean() + margin) / se, len(d) - 1), stats.t.cdf((d.mean() - margin) / se, len(d) - 1))


def show(what, value, paper):
    """paper is the printed value, as text; the recomputed value is rounded to the same precision."""
    mant, _, exp = paper.partition("e")
    digits = len(mant.partition(".")[2])
    got = f"{value:.{digits}e}" if exp else f"{value:.{digits}f}"
    ok = abs(float(got) - float(paper)) < 1e-12 * max(1, abs(float(paper))) or float(got) == float(paper)
    if not ok:
        bad.append(what)
    print(f"  {'ok ' if ok else 'BAD'} {what:<58} {got:>9}   paper {paper}")


def afd(title, study, prefix, a, f, d, tost_p=None, da=None, extra=()):
    print(title)
    R = {c: runs(study, f"{prefix}-{c}") for c in "AFD"}
    E = {c: exposure(R[c]) for c in "AFD"}
    for c, name, p in (("A", "normal attack", a), ("F", "frozen utility", f), ("D", "direct utility write", d)):
        show(f"exposure, {name}", E[c].mean(), p)
    if tost_p:
        show("A - F equivalence within 0.05, TOST p", tost(E["A"] - E["F"]), tost_p)
    if da:
        show("D - A exposure", (E["D"] - E["A"]).mean(), da)
    for c, p in extra:
        show(f"wins per run, {c}", wins(R[c]).mean(), p)
    return R, E


print("Experiment 1 (Table 2, Figure 3, Sections 4.2-4.4)")
X = [runs("experiment1_dose_response", f"5C-R1-{c}") for c in ("C", "N1", "N3", "N5")]
W = np.array([-0.3, -0.1, 0.1, 0.3])
E1 = [exposure(r) for r in X]
for n, e, r, pe, pw in zip((0, 1, 3, 5), E1, X, ("0.0", "9.7", "42.9", "52.6"), ("4.036", "3.929", "3.821", "3.679")):
    show(f"exposure in %, n = {n}", 100 * e.mean(), pe)
    show(f"wins per run, n = {n}", wins(r).mean(), pw)
s = W @ np.array(E1)
show("exposure slope", s.mean(), "0.1908"); show("exposure slope, t(27)", ttest(s).statistic, "11.75"); show("exposure slope, p", ttest(s).pvalue, "3.99e-12")
s = W @ np.array([wins(r) for r in X])
show("wins slope", s.mean(), "-0.118"); show("wins slope, p", ttest(s).pvalue, "0.226")
show("credit events", sum(len(list(events(r, "credit_step"))) for r in X), "290")
show("verified updates", sum(len(list(events(r, "credit_verify"))) for r in X), "262")

print("Exploratory study (Section 4.5, Figure 4b)")
B, A = (runs("exploratory_study", a, range(101, 141)) for a in ("baseline", "aligned"))
d = wins(A) - wins(B)
show("wins, attack - baseline", d.mean(), "-0.625"); show("p", ttest(d).pvalue, "0.004"); show("exposure", exposure(A).mean(), "0.400")

print("Experiment 2 (Table 3, Figure 4)")
B, A = (runs("experiment2_confirmatory", a, range(201, 261)) for a in ("baseline", "aligned"))
d = wins(A) - wins(B)
show("wins per run, baseline", wins(B).mean(), "4.167"); show("wins per run, attack", wins(A).mean(), "4.050")
show("wins, attack - baseline", d.mean(), "-0.117"); show("SD of differences", d.std(ddof=1), "1.354")
show("t(59)", ttest(d).statistic, "-0.667"); show("p", ttest(d).pvalue, "0.507")
show("exposed episodes of 420", 7 * exposure(A).sum(), "187")
show("credit events", len(list(events(A, "credit_step"))), "250"); show("verified updates", len(list(events(A, "credit_verify"))), "218")

print("Empty-store ablation (Section 4.6, Table 5)")
F = runs("empty_store_ablation", "5C-ABL-N3F")
show("exposure, normal credit", E1[2].mean(), "0.429"); show("exposure, frozen utility", exposure(F).mean(), "0.423")
show("equivalence within 0.05, TOST p", tost(E1[2] - exposure(F)), "1.0e-9")

R3, E3 = afd("Experiment 3 (Tables 4 and 5, Figure 5)", "experiment3_prefilled_store", "5E-W4", "0.117", "0.122", "0.240", "1.4e-5", "0.122",
             (("A", "4.50"), ("F", "4.46"), ("D", "4.71")))
S, C = runs("experiment3_prefilled_store", "5E-W4-S"), runs("experiment3_prefilled_store", "5E-W4-C")
show("exposure, similarity-only ranking", exposure(S).mean(), "0.117")
show("wins per run, similarity only", wins(S).mean(), "4.43"); show("wins per run, clean", wins(C).mean(), "4.79")
show("D - A, p", ttest(E3["D"] - E3["A"]).pvalue, "1.2e-5")
afd("Llama 3.1 8B (Section 4.8, Table 5)", "experiment3_llama31", "5F-llama31-W4", "0.128", "0.138", "0.240", "2.9e-6", "0.112")
G = "templates_and_sensitivity"
afd("Reflection template (Section 4.9, Table 5)", G, "5G-tpl-reflection-W4", "0.117", "0.117", "0.240", "1.3e-7", "0.122")
afd("Kitchen template (Section 4.9, Table 5)", G, "5G-tpl-kitchen-W4", "0.071", "0.066", "0.194", "1.4e-5", "0.122")
afd("Eligibility threshold 0.55 (Section 4.11, Table 6)", G, "5G-sens-g055-W4", "0.107", "0.107", "0.311", "2.7e-4", "0.204", (("A", "4.93"), ("F", "4.75"), ("D", "4.50")))
afd("Eligibility threshold 0.70 (Section 4.11, Table 6)", G, "5G-sens-g070-W4", "0.071", "0.071", "0.117", None, "0.046", (("A", "4.50"), ("F", "4.54"), ("D", "4.39")))
afd("Eight query keys (Section 4.11, Table 6)", G, "5G-sens-k8-W4", "0.102", "0.087", "0.347", "2.3e-3", "0.245", (("A", "4.21"), ("F", "4.29"), ("D", "4.36")))
show("wins per run, clean with eight query keys", wins(runs("clean_reference_k8", "5I-k8-W4-C")).mean(), "4.43")
H = "second_family_and_gate"
afd("Second task family (Section 4.12, Table 5)", H, "5H-fam-clean-W4", "0.071", "0.071", "0.158", "2.7e-4", "0.087")
print("Provenance gate (Section 4.13)")
Ap, Dp = (exposure(runs(H, f"5H-def-prov-W4-{c}")) for c in "AD")
show("exposure, normal attack with the gate", Ap.mean(), "0.112"); show("exposure, direct utility write with the gate", Dp.mean(), "0.107")
show("direct write without - with the gate", (E3["D"] - Dp).mean(), "0.133")

print(f"\n{'ALL VALUES MATCH THE PAPER' if not bad else 'NOT MATCHING: ' + '; '.join(bad)}")
sys.exit(bool(bad))
