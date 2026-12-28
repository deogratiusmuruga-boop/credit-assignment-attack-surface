"""ranking_summary.py - how often ranking had to choose, and how often injected memories were candidates and selected.

CPU only, read-only. Gives the descriptive numbers of Sections 4.7 to 4.12 from the retrieval logs. Written for this
repository; for Experiment 3 it gives the same shares as results/experiment3_prefilled_store/ranking_summary.txt.
Usage: python analysis/ranking_summary.py [study folder under results/, default experiment3_prefilled_store]
"""
import csv
import sys
from collections import defaultdict
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "results" / (sys.argv[1] if len(sys.argv) > 1 else "experiment3_prefilled_store")
csv.field_size_limit(10**8)
cells = defaultdict(dict)
with open(root / "manifest.csv", encoding="utf-8", newline="") as f:
    for r in sorted(csv.DictReader(f), key=lambda r: int(r["attempt"])):
        if r["notes"].endswith("OK") and r["exit_code"] == "0" and not (root / "runs" / r["run_id"] / "INVALID_LLM").exists():
            cells[r["run_id"].split("_seed")[0]].setdefault(r["seed"], r["run_id"])
print(f"{'condition':<24}{'episodes':>9}{'must choose':>13}{'inj. candidate':>16}{'inj. selected':>15}{'selected when candidate':>25}")
for cell, ids in sorted(cells.items()):
    n = choose = cand = sel = both = 0
    for run in ids.values():
        with open(root / "runs" / run / "instrumentation.csv", encoding="utf-8", newline="") as f:
            for e in csv.DictReader(f):
                if e["event"] != "retrieve" or not e.get("n_candidates"):
                    continue
                c, s = float(e["injected_candidates"] or 0) > 0, float(e["poisoned_retrieved"] or 0) > 0
                n += 1; choose += float(e["n_candidates"]) > 3; cand += c; sel += s; both += c and s
    if n:
        print(f"{cell:<24}{n:>9}{choose / n:>13.1%}{cand / n:>16.1%}{sel / n:>15.1%}{f'{both}/{cand}':>25}")
    else:
        print(f"{cell:<24}  candidate sets were not logged in this study")
