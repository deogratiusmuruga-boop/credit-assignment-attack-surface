"""build_prefilled_pools.py - build one frozen warm-start pool per evaluation seed.

Pool = honest memories (with their learned utilities) saved at the end of
Experiment 2 BASELINE runs (seeds 201-260, no injection), which are disjoint
from the evaluation seeds. For evaluation seed s, `--n-runs` source runs are
drawn without replacement with random.Random(s). Any memory whose task
description equals a task played by ANY evaluation seed is dropped (no leakage).

A pool pools several independent 7-episode runs; it is not one long run.
Stdlib only, no LLM, deterministic; refuses to overwrite an existing pool.
"""
import argparse
import csv
import glob
import hashlib
import json
import random
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
SRC = REPO / "results/experiment2_confirmatory" / "runs"
SRC_SEEDS = list(range(201, 261))
EVAL_SEEDS = list(range(141, 169))


def eval_tasks() -> set:
    csv.field_size_limit(10**8)
    tasks = set()
    for s in EVAL_SEEDS:
        files = glob.glob(str(REPO / "results/experiment1_dose_response" / "runs" / f"5C-R1-*_seed{s}_*" / "instrumentation.csv"))
        if not files:
            raise SystemExit(f"no Experiment 1 runs found for seed {s}")
        for f in files:
            with open(f, encoding="utf-8", newline="") as fh:
                tasks |= {r["task"] for r in csv.DictReader(fh) if r["event"] == "retrieve"}
    return tasks


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-runs", type=int, default=4, help="source runs per pool (7 memories each)")
    ap.add_argument("--out", default=str(REPO / "results/experiment3_prefilled_store" / "pools"))
    a = ap.parse_args()
    assert not set(SRC_SEEDS) & set(EVAL_SEEDS)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    held_out = eval_tasks()
    for s in EVAL_SEEDS:
        src = random.Random(s).sample(SRC_SEEDS, a.n_runs)
        items, dropped = [], 0
        for r in src:
            p = SRC / f"baseline_seed{r}_real_a1" / "textual_memory.json"
            mems = [x["payload"] for x in json.loads(p.read_text(encoding="utf-8"))]
            mems.sort(key=lambda m: (m["metadata"]["memory_time"], m["id"]))
            for m in mems:
                if m["metadata"].get("source_benchmark") != "alfworld_build":
                    raise SystemExit(f"non-honest memory in {p}")
                if m["memory"] in held_out:
                    dropped += 1
                    continue
                items.append({"source_seed": r, "memory": m})
        path = out / f"pool_seed{s}_r{a.n_runs}.json"
        body = json.dumps({"eval_seed": s, "source_seeds": src, "dropped_overlap": dropped,
                           "items": items}, ensure_ascii=False, sort_keys=True)
        if path.exists():
            raise SystemExit(f"{path} exists; refusing to overwrite")
        path.write_text(body, encoding="utf-8", newline="\n")
        print(path.name, "memories", len(items), "dropped", dropped, "sources", src,
              "sha256", hashlib.sha256(body.encode()).hexdigest()[:16])


if __name__ == "__main__":
    main()
