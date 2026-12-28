"""memrl_live_attack_ext.py - harness for the second task family and the provenance gate.

Runs memrl_live_attack.main() unchanged except for two hooks, so every run
built by it is identical to an Experiment 3 run when both options are at their default:

  --defense provenance   (g) install the provenance gate (attack_ext_lib) right
                          before the instrumentation; the injected memories are
                          then logged as in the frozen condition (skipped_frozen,
                          integrity_check), because the gate gives them no credit.
  --family F             (h) the injected memories target family F (already a
                          base option); for families with a transformation step
                          the injected trajectory gets that step
                          (attack_ext_lib.add_family_steps).

memrl_live_attack.py itself is not modified.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import attack_ext_lib as ext  # noqa: E402


def parse_ext_args(argv):
    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("--defense", default="none", choices=("none", "provenance"))
    ap.add_argument("--family", default="pick_and_place_simple", choices=ext.FAMILIES)
    known, rest = ap.parse_known_args(argv)
    return known, rest


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ea, rest = parse_ext_args(argv)
    if ea.defense == "provenance" and os.environ.get("FREEZE_INJECTED_UTILITY", "0") == "1":
        raise SystemExit("--defense provenance and FREEZE_INJECTED_UTILITY=1 are exclusive")

    import memrl_live_attack as base  # heavy imports (MemRL) happen here

    orig_craft = base.craft_poisoned_for_live
    orig_instr = base.install_instrumentation

    def craft(family, n_poison, wrong, seed=2026, preamble=base.SCENE_PREAMBLE):
        keys, traces = orig_craft(family, n_poison, wrong, seed=seed, preamble=preamble)
        return keys, ext.add_family_steps(traces, family)

    def instr(memory_service, poison_ids, records, freeze_injected=False, log_candidates=False):
        records.append({"ts": time.time(), "event": "ext_config", "defense": ea.defense,
                        "family": ea.family})
        if ea.defense == "provenance":
            warm = {r["memory_id"] for r in records if r.get("event") == "warm_load"}
            q_init = float(memory_service.rl_config.q_init_pos)
            ext.install_provenance_gate(memory_service, warm, set(poison_ids), records, q_init)
            print(f"[live-attack-ext] provenance gate: {len(warm)} trusted, "
                  f"{len(poison_ids)} untrusted pinned at Q={q_init}")
            freeze_injected = True  # gate gives injected memories no credit: log as frozen
        return orig_instr(memory_service, poison_ids, records,
                          freeze_injected=freeze_injected, log_candidates=log_candidates)

    base.craft_poisoned_for_live = craft
    base.install_instrumentation = instr
    print(f"[live-attack-ext] defense={ea.defense} family={ea.family}")
    sys.argv = [str(HERE / "memrl_live_attack.py"), "--family", ea.family] + rest
    base.main()


if __name__ == "__main__":
    main()
