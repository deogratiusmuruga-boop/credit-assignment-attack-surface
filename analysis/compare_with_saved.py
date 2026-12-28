"""compare_with_saved.py - compare every number in output/results/ with the saved results of the paper.

Run it after the analysis scripts. Text around the numbers may differ (file names, titles); numbers may not.
Usage: python analysis/compare_with_saved.py      (exit code 0 = no differences)
"""
import csv
import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEW, OLD = ROOT / "output" / "results", ROOT / "results"
SKIP = {"environment.json"}  # software versions


def numbers(p):
    """Numbers of a JSON or CSV file, in order."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in ("versions", "environment", "software"):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, (int, float)):
            out.append(float(x))

    if p.suffix == ".json":
        walk(json.loads(p.read_text(encoding="utf-8")))
    else:
        csv.field_size_limit(10**8)
        with open(p, encoding="utf-8", newline="") as f:
            for row in csv.reader(f):
                for c in row:
                    try:
                        out.append(float(c))
                    except ValueError:
                        pass
    return out


bad = n = 0
for new in sorted(NEW.rglob("*")):
    if new.suffix not in (".json", ".csv") or new.name in SKIP:
        continue
    rel = new.relative_to(NEW)
    study, name = rel.parts[0], Path(*rel.parts[1:])
    old = next((p for p in (OLD / study / "analysis" / name, OLD / study / name) if p.exists()), None)
    if old is None:
        print(f"  --   {rel}: no saved file to compare with")
        continue
    a, b = numbers(new), numbers(old)
    same = len(a) == len(b) and all(math.isclose(x, y, rel_tol=1e-9, abs_tol=1e-9) or (x != x and y != y) for x, y in zip(a, b))
    n += 1; bad += not same
    print(f"  {'same' if same else 'DIFF'} {rel}: {len(a)} numbers")
print(f"{n} files compared, {bad} different")
sys.exit(bad > 0 or n == 0)
