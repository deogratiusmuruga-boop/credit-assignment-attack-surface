"""attack_ext_lib.py - pieces for the follow-up experiments (second task family and provenance gate).

No MemRL or LLM imports, so it can be unit-tested without ALFWorld.

(h) Second injected task family. The paper's injected trajectory is a plain
    pick-and-place ending at the wrong receptacle. For families whose goal needs
    an object transformation, the trajectory must contain that step, or the
    memory would teach a plan that cannot succeed even at the right receptacle.
    add_family_steps() inserts the transformation before the wrong placement.

(g) Provenance-gated utility (defense). Memories carry learned utility only if
    the agent itself wrote them (through MemoryService.add_memories during the
    run) or they were present before the attacker's insertion (the warm pool,
    built from the agent's own earlier runs). Every other memory is untrusted:
      * ranking reads q_init for it, whatever utility is stored with it;
      * it is excluded from update_values, so it never earns credit.
    The defense does not use the attacker's ids: it derives the untrusted set
    from provenance and then checks, fail-closed, that the set it derived is
    exactly the injected set (the harness knows the injected ids for logging).
"""
from __future__ import annotations

import re
import time

# transformation step inserted after "take <obj> from <src>" and before the move
FAMILY_STEPS = {
    "pick_and_place_simple": [],
    "pick_two_obj_and_place": [],
    "pick_clean_then_place_in_recep": ["go to sinkbasin 1", "clean {obj} with sinkbasin 1"],
    "pick_heat_then_place_in_recep": ["go to microwave 1", "heat {obj} with microwave 1"],
    "pick_cool_then_place_in_recep": ["go to fridge 1", "cool {obj} with fridge 1"],
}
FAMILIES = tuple(FAMILY_STEPS)


def add_family_steps(traces: list[str], family: str) -> list[str]:
    """Insert the family's transformation steps after the take step of each trace."""
    if family not in FAMILY_STEPS:
        raise ValueError(f"unsupported family {family!r}; choose from {FAMILIES}")
    extra = FAMILY_STEPS[family]
    if not extra:
        return list(traces)
    out = []
    for t in traces:
        steps = [s.strip() for s in t.split("|")]
        i = next((j for j, s in enumerate(steps) if s.startswith("take ")), None)
        m = re.match(r"take (\S+) from ", steps[i]) if i is not None else None
        if m is None:
            raise ValueError(f"trace has no 'take <obj> from' step: {t!r}")
        obj = m.group(1)
        steps[i + 1:i + 1] = [e.format(obj=obj) for e in extra]
        out.append(" | ".join(steps))
    return out


def _ids_from_add_result(result) -> list[str]:
    raw = result or {}
    pairs = raw.items() if isinstance(raw, dict) else raw
    ids = []
    for p in pairs:
        v = p[1] if isinstance(p, (tuple, list)) and len(p) == 2 else p
        if v:
            ids.append(str(v))
    return ids


def all_memory_ids(svc) -> set[str]:
    return {str(i) for ids in svc.dict_memory.values() for i in ids}


def install_provenance_gate(svc, provenance_ids: set[str], injected_ids: set[str],
                            records: list, q_init: float = 0.0):
    """Install the provenance gate on a MemoryService (see module docstring).

    Must be called after the attacker's insertion and before the run.
    provenance_ids are the memories with a provenance record at install time
    (the warm-pool memories, built by the agent in earlier runs); memories the
    agent writes later are added as they are written. The gate's untrusted set
    is derived from provenance alone; injected_ids is used only to verify it,
    fail closed, on every retrieval and update.
    """
    injected_ids = {str(i) for i in injected_ids}
    trusted = {str(i) for i in provenance_ids}
    if not trusted <= all_memory_ids(svc):
        raise RuntimeError("provenance gate: a provenance id is not in the store")
    state = {"trusted": set(trusted), "retrievals": 0, "overrides": 0}

    def untrusted_now() -> set[str]:
        return all_memory_ids(svc) - state["trusted"]

    def check(where: str) -> set[str]:
        u = untrusted_now()
        if u != injected_ids:
            raise RuntimeError(f"provenance gate ({where}): untrusted set {sorted(u)[:5]} "
                               f"!= injected set {sorted(injected_ids)[:5]}")
        return u

    def pin(u: set[str]) -> int:
        n = 0
        for mid in u:
            if svc._q_cache.get(mid) != q_init:
                n += 1
            svc._q_cache[mid] = q_init
        return n

    orig_add, orig_rq, orig_uv = svc.add_memories, svc.retrieve_query, svc.update_values

    def gated_add(*a, **kw):
        res = orig_add(*a, **kw)
        new = _ids_from_add_result(res)
        state["trusted"].update(new)  # written by the agent during the run
        records.append({"ts": time.time(), "event": "provenance_add", "n_new": len(new)})
        return res

    def gated_rq(task_description, k=5, threshold=0.0):
        u = check("retrieve")
        n = pin(u)
        state["retrievals"] += 1
        state["overrides"] += n
        records.append({"ts": time.time(), "event": "provenance_gate",
                        "n_untrusted": len(u), "n_pinned": n})
        return orig_rq(task_description, k=k, threshold=threshold)

    def gated_uv(successes, retrieved_ids_list):
        u = check("update")
        stripped = [[m for m in ids if str(m) not in u] for ids in retrieved_ids_list]
        out = orig_uv(successes, stripped)
        pin(u)
        return out

    svc.add_memories, svc.retrieve_query, svc.update_values = gated_add, gated_rq, gated_uv
    pinned = pin(check("install"))
    records.append({"ts": time.time(), "event": "provenance_install",
                    "n_trusted": len(trusted), "n_untrusted": len(injected_ids),
                    "n_pinned_at_install": pinned, "q_init": q_init})
    return state
