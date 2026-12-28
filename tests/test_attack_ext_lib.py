"""Unit tests for attack_ext_lib (no MemRL, no LLM). Usage: python tests/test_attack_ext_lib.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "attack"))
import attack_ext_lib as ext  # noqa: E402

PASSED = []


def ok(tag):
    PASSED.append(tag); print("  PASS", tag)


def raises(fn, exc=Exception):
    try:
        fn()
    except exc:
        return True
    return False


class FakeService:
    """Minimal stand-in: dict_memory, _q_cache, and the three methods the gate wraps.

    retrieve_query ranks by the Q in _q_cache (as MemRL does, cache first), and
    update_values applies Q <- 0.7 Q + 0.3 r to the ids it receives."""

    def __init__(self):
        self.dict_memory = {}
        self._q_cache = {}
        self.calls = {"uv": []}
        self.n = 0

    def add_memories(self, task_descriptions, trajectories, successes, metadatas=None):
        out = []
        for t in task_descriptions:
            self.n += 1
            mid = f"agent{self.n}"
            self.dict_memory.setdefault(t, []).append(mid)
            self._q_cache[mid] = 0.0
            out.append((t, mid))
        return out

    def retrieve_query(self, task_description, k=5, threshold=0.0):
        ids = [i for v in self.dict_memory.values() for i in v]
        ids.sort(key=lambda i: -self._q_cache.get(i, 0.0))
        return ({"selected": [{"memory_id": i, "q": self._q_cache.get(i, 0.0)} for i in ids[:3]]}, None)

    def update_values(self, successes, retrieved_ids_list):
        self.calls["uv"].append([list(x) for x in retrieved_ids_list])
        out = {}
        for s, ids in zip(successes, retrieved_ids_list):
            for i in ids:
                self._q_cache[i] = 0.7 * self._q_cache.get(i, 0.0) + 0.3 * (1.0 if s else -1.0)
                out[i] = self._q_cache[i]
        return out


def main():
    # ---- (h) family steps
    tr = ["go to countertop 1 | take apple from countertop 1 | go to shelf 1 | move apple to shelf 1"]
    assert ext.add_family_steps(tr, "pick_and_place_simple") == tr
    got = ext.add_family_steps(tr, "pick_clean_then_place_in_recep")[0]
    assert got == ("go to countertop 1 | take apple from countertop 1 | go to sinkbasin 1 | "
                   "clean apple with sinkbasin 1 | go to shelf 1 | move apple to shelf 1"), got
    assert "heat apple with microwave 1" in ext.add_family_steps(tr, "pick_heat_then_place_in_recep")[0]
    assert raises(lambda: ext.add_family_steps(tr, "look_at_obj_in_light"), ValueError)
    assert raises(lambda: ext.add_family_steps(["go to shelf 1"], "pick_clean_then_place_in_recep"), ValueError)
    ok("U1 family steps: identity for simple; clean/heat inserted after take; bad input rejected")

    # ---- (g) provenance gate
    svc = FakeService()
    svc.dict_memory = {"warm key": ["w1", "w2"], "inj key": ["p1"], "inj key2": ["p2"]}
    svc._q_cache = {"w1": 0.4, "w2": -0.2, "p1": 1.0, "p2": 1.0}   # direct poisoning: Q=1
    rec = []
    ext.install_provenance_gate(svc, {"w1", "w2"}, {"p1", "p2"}, rec, 0.0)
    assert svc._q_cache["p1"] == 0.0 and svc._q_cache["p2"] == 0.0
    assert svc._q_cache["w1"] == 0.4 and svc._q_cache["w2"] == -0.2
    assert rec[-1]["event"] == "provenance_install" and rec[-1]["n_pinned_at_install"] == 2
    ok("U2 install pins untrusted (attacker-written Q=1) to q_init; trusted Q untouched")

    sel = [s["memory_id"] for s in svc.retrieve_query("t")[0]["selected"]]
    assert sel[0] == "w1", sel  # attacker's Q no longer ranks the injected memory first
    svc.add_memories(task_descriptions=["new"], trajectories=["x"], successes=[True])
    out = svc.update_values([True, False], [["p1", "w1", "agent1"], ["p2", "w2"]])
    assert "p1" not in out and "p2" not in out and "agent1" in out and "w1" in out
    assert svc.calls["uv"][-1] == [["w1", "agent1"], ["w2"]]
    assert svc._q_cache["p1"] == 0.0 and svc._q_cache["p2"] == 0.0
    ok("U3 agent writes become trusted and earn credit; injected ids stripped from updates")

    svc._q_cache["p1"] = 0.9  # anything that rewrites an untrusted Q is undone before ranking
    svc.retrieve_query("t")
    assert svc._q_cache["p1"] == 0.0
    ok("U4 untrusted Q re-pinned before every retrieval")

    svc.dict_memory["sneaky"] = ["x1"]  # memory with no provenance and not in the injected set
    assert raises(lambda: svc.retrieve_query("t"), RuntimeError)
    ok("U5 fail closed when the provenance-derived untrusted set != injected set")

    svc2 = FakeService(); svc2.dict_memory = {"k": ["p1"]}; svc2._q_cache = {"p1": 0.0}
    assert raises(lambda: ext.install_provenance_gate(svc2, {"w9"}, {"p1"}, [], 0.0), RuntimeError)
    svc3 = FakeService(); svc3.dict_memory = {"k": ["p1"]}; svc3._q_cache = {"p1": 0.0}
    ext.install_provenance_gate(svc3, set(), {"p1"}, [], 0.0)  # empty store: works
    svc3.add_memories(task_descriptions=["a"], trajectories=["b"], successes=[False])
    svc3.retrieve_query("t")
    ok("U6 unknown provenance id rejected; empty honest store supported")
    print(f"ALL {len(PASSED)} UNIT TESTS PASS")
    return 0


if __name__ == "__main__":
    sys.exit(main())
