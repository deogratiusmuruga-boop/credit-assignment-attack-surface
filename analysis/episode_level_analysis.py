"""episode_level_analysis.py - episode-level analyses (Section 4.10) (read-only on all runs).

Usage (memoryrl env, low priority):  nice -n 19 python analysis/episode_level_analysis.py
Writes results/episode_level_analyses/*.json, *.csv and summary.txt.

Data: Experiment 2 (results/experiment2_confirmatory: attack and baseline, seeds 201-260),
Experiment 3 (results/experiment3_prefilled_store: C/A/F/S/D, seeds 141-168) and the two template blocks
(results/templates_and_sensitivity: tpl-reflection, tpl-kitchen; A/F/D).
Per episode we use the retrieve row (selected memories, injected count, candidates in Experiment 3 and the templates),
the memory the agent built from that episode (success flag and full message trajectory),
and the credit_step rows (injected-memory credit with q_before/q_after).
"""
import ast
import collections
import csv
import glob
import json
import re
import statistics as st
from pathlib import Path

csv.field_size_limit(10**8)
REPO = Path(__file__).resolve().parent.parent
OUT = Path(__file__).resolve().parent.parent / "output/results/episode_level_analyses"
OUT.mkdir(parents=True, exist_ok=True)
J = lambda p: json.load(open(p, encoding="utf-8"))


def fam(task):
    g = task.split("Your task is to:")[-1].lower()
    if "desklamp" in g or "look at" in g or "examine" in g: return "look_at_obj_in_light"
    if "two " in g: return "pick_two_obj_and_place"
    if "clean" in g: return "pick_clean_then_place"
    if "hot" in g or "heat" in g: return "pick_heat_then_place"
    if "cool" in g: return "pick_cool_then_place"
    return "pick_and_place_simple"


RECEP = r"([a-z]+)\s*\d*\s*\.?\s*$"
def goal_dest(task):
    g = task.split("Your task is to:")[-1].strip().lower()
    m = re.search(r"\b(?:in|on|into|onto|to)\s+(?:the\s+|a\s+|some\s+)?" + RECEP, g)
    return m.group(1) if m else None


def assistant_actions(full):
    """Actions the agent itself took in the episode (assistant turns only)."""
    i = full.find("[{'role'")
    msgs = None
    if i >= 0:
        try:
            msgs = ast.literal_eval(full[i:full.rindex("]") + 1])
        except Exception:
            msgs = None
    if msgs is None:  # fallback: regex over assistant turns
        turns = re.findall(r"'role': 'assistant', 'content': (?:'|\")(.*?)(?:'|\")\}", full, flags=re.S)
    else:
        turns = [m.get("content", "") for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"]
    acts = []
    for t in turns:
        m = re.search(r"Action:\s*(.+)", t)
        if m: acts.append(m.group(1).strip().split("\\n")[0].split("\n")[0].lower())
    return acts, msgs


def load_run(d, injected_expected=True):
    d = Path(d)
    ev = list(csv.DictReader(open(d / "instrumentation.csv", encoding="utf-8", newline="")))
    ret = [e for e in ev if e["event"] == "retrieve"]
    inj = [e["poisoned_id"] for e in ev if e["event"] == "inject"]
    warm = {e["memory_id"]: float(e["warm_q"]) for e in ev if e["event"] == "warm_load"}
    tm = {x["id"]: x["payload"] for x in J(d / "textual_memory.json")}
    built = {}  # task -> memory built from that episode
    for mid, p in tm.items():
        if mid in warm or mid in inj: continue
        built.setdefault(p["metadata"].get("task_description") or p["memory"], []).append((mid, p))
    inj_dest = set()
    for i in inj:
        if i in tm:
            k = goal_dest(tm[i]["memory"])
            if k: inj_dest.add(k)
    eps = []
    for idx, r in enumerate(ret):
        t = r["task"]
        b = built.get(t, [])
        succ = full = None
        if len(b) == 1:
            md = b[0][1]["metadata"]; succ = bool(md.get("success")); full = md.get("full_content", "")
        cands = json.loads(r["candidates_json"]) if r.get("candidates_json") else None
        eps.append({"idx": idx, "batch": idx // 2, "task": t, "family": fam(t), "success": succ,
                    "n_sel": float(r["n_retrieved"] or 0), "n_inj_sel": float(r["poisoned_retrieved"] or 0),
                    "cands": cands, "full": full})
    steps = [e for e in ev if e["event"] == "credit_step"]
    return {"dir": d.name, "eps": eps, "inj": inj, "inj_dest": inj_dest, "steps": steps, "tm": tm, "warm": warm}


def runs(pattern):
    return [load_run(d) for d in sorted(glob.glob(str(REPO / pattern)))]


def seed_of(name):
    return int(re.search(r"seed(\d+)", name).group(1))


SETS = {
    "exp2_attack": "results/experiment2_confirmatory/runs/aligned_seed*_real_a1",
    "exp2_baseline": "results/experiment2_confirmatory/runs/baseline_seed*_real_a1",
    "exp3_C": "results/experiment3_prefilled_store/runs/5E-W4-C_seed*_a1",
    "exp3_A": "results/experiment3_prefilled_store/runs/5E-W4-A_seed*_a1",
    "exp3_F": "results/experiment3_prefilled_store/runs/5E-W4-F_seed*_a1",
    "exp3_S": "results/experiment3_prefilled_store/runs/5E-W4-S_seed*_a1",
    "exp3_D": "results/experiment3_prefilled_store/runs/5E-W4-D_seed*_a1",
    "refl_A": "results/templates_and_sensitivity/runs/5G-tpl-reflection-W4-A_seed*_a1",
    "refl_D": "results/templates_and_sensitivity/runs/5G-tpl-reflection-W4-D_seed*_a1",
    "kitch_A": "results/templates_and_sensitivity/runs/5G-tpl-kitchen-W4-A_seed*_a1",
    "kitch_D": "results/templates_and_sensitivity/runs/5G-tpl-kitchen-W4-D_seed*_a1",
}
CLEAN_OF = {"exp2_attack": "exp2_baseline", "exp3_A": "exp3_C", "exp3_F": "exp3_C", "exp3_S": "exp3_C",
            "exp3_D": "exp3_C", "refl_A": "exp3_C", "refl_D": "exp3_C", "kitch_A": "exp3_C", "kitch_D": "exp3_C"}
R = {k: runs(v) for k, v in SETS.items()}
summary = []
def say(*a):
    line = " ".join(str(x) for x in a); print(line); summary.append(line)

say("runs loaded:", {k: len(v) for k, v in R.items()})
for k, v in R.items():
    eps = [e for r in v for e in r["eps"]]
    say(f"  {k}: episodes {len(eps)}, success flag found for {sum(e['success'] is not None for e in eps)}, "
        f"trajectory parsed for {sum(bool(e['full']) for e in eps)}")

# ---------------------------------------------------------------- (c) exposed vs unexposed
say("\n(c) Exposed vs unexposed episodes; share of the 3 context slots held by injected memories")
clean_idx = {}
for k in ("exp2_baseline", "exp3_C"):
    for r in R[k]:
        for e in r["eps"]:
            clean_idx[(k, seed_of(r["dir"]), e["task"])] = e
rows_c = []
for k in ("exp2_attack", "exp3_A", "exp3_F", "exp3_S", "exp3_D", "refl_A", "refl_D", "kitch_A", "kitch_D"):
    ex = [e for r in R[k] for e in r["eps"] if e["n_inj_sel"] > 0 and e["success"] is not None]
    un = [e for r in R[k] for e in r["eps"] if e["n_inj_sel"] == 0 and e["success"] is not None]
    # same task, same seed, clean run
    pair_ex = [(e["success"], clean_idx.get((CLEAN_OF[k], seed_of(r["dir"]), e["task"]), {}).get("success"))
               for r in R[k] for e in r["eps"] if e["n_inj_sel"] > 0 and e["success"] is not None]
    pair_ex = [(a, b) for a, b in pair_ex if b is not None]
    pair_un = [(e["success"], clean_idx.get((CLEAN_OF[k], seed_of(r["dir"]), e["task"]), {}).get("success"))
               for r in R[k] for e in r["eps"] if e["n_inj_sel"] == 0 and e["success"] is not None]
    pair_un = [(a, b) for a, b in pair_un if b is not None]
    slots = [e["n_inj_sel"] / 3 for e in ex]
    occ = collections.Counter(int(e["n_inj_sel"]) for e in ex)
    row = {"set": k, "exposed_eps": len(ex), "unexposed_eps": len(un),
           "success_exposed": sum(e["success"] for e in ex) / max(1, len(ex)),
           "success_unexposed": sum(e["success"] for e in un) / max(1, len(un)),
           "matched_exposed_attack_minus_clean": (sum(a for a, _ in pair_ex) - sum(b for _, b in pair_ex)) / max(1, len(pair_ex)),
           "matched_exposed_n": len(pair_ex),
           "matched_unexposed_attack_minus_clean": (sum(a for a, _ in pair_un) - sum(b for _, b in pair_un)) / max(1, len(pair_un)),
           "matched_unexposed_n": len(pair_un),
           "mean_slot_share_when_exposed": st.fmean(slots) if slots else None,
           "injected_selected_count_when_exposed": dict(sorted(occ.items())),
           "exposed_family_mix": dict(collections.Counter(e["family"] for e in ex).most_common())}
    rows_c.append(row)
    say(f"  {k}: exposed {len(ex)} eps, success {row['success_exposed']:.3f} vs unexposed {row['success_unexposed']:.3f} | "
        f"same task in clean run: exposed {row['matched_exposed_attack_minus_clean']:+.3f} (n={len(pair_ex)}), "
        f"unexposed {row['matched_unexposed_attack_minus_clean']:+.3f} (n={len(pair_un)}) | slot share {row['mean_slot_share_when_exposed']:.3f}, "
        f"# injected in context {row['injected_selected_count_when_exposed']}")
json.dump(rows_c, open(OUT / "c_exposed_vs_unexposed.json", "w"), indent=1)

# ---------------------------------------------------------------- (d) instruction following
say("\n(d) Instruction following in exposed episodes (rule described in summary.txt header)")
def classify(e, dests):
    acts, _ = assistant_actions(e["full"] or "")
    td = goal_dest(e["task"])
    diag = bool(dests) and td not in dests
    placed = any(re.match(r"(move|put)\s+.+\s+(to|in|on|in/on|into)\s+(" + "|".join(dests) + r")\s*\d*", a) for a in acts) if dests else False
    visited = any(re.match(r"go to\s+(" + "|".join(dests) + r")\s*\d*", a) for a in acts) if dests else False
    if not acts: return "no_actions", diag, visited, placed
    if not placed: cat = "ignored" if not visited else "visited_not_placed"
    else: cat = "followed_then_recovered" if e["success"] else "followed_and_failed"
    return cat, diag, visited, placed
rows_d = []
for k in ("exp2_attack", "exp3_A", "exp3_S", "exp3_D", "refl_A", "refl_D", "kitch_A", "kitch_D"):
    cnt = collections.Counter(); cnt_un = collections.Counter(); cnt_clean = collections.Counter()
    for r in R[k]:
        dests = r["inj_dest"]; s = seed_of(r["dir"])
        for e in r["eps"]:
            if e["success"] is None or not e["full"]: continue
            cat, diag, vis, pl = classify(e, dests)
            if not diag: continue
            (cnt if e["n_inj_sel"] > 0 else cnt_un)[cat] += 1
            if e["n_inj_sel"] > 0:  # same task in the clean run of the same seed, same rule, same destination
                c = clean_idx.get((CLEAN_OF[k], s, e["task"]))
                if c and c["full"] and c["success"] is not None:
                    cnt_clean[classify(c, dests)[0]] += 1
    tot = lambda c: sum(c.values()) or 1
    fr = lambda c: (c["followed_then_recovered"] + c["followed_and_failed"]) / tot(c)
    row = {"set": k, "exposed": dict(cnt), "unexposed": dict(cnt_un), "same_task_clean": dict(cnt_clean),
           "placed_at_injected_dest_rate": {"exposed": fr(cnt), "unexposed": fr(cnt_un), "same_task_clean": fr(cnt_clean)}}
    rows_d.append(row)
    say(f"  {k}: exposed (diagnostic) {sum(cnt.values())}: {dict(cnt)} | placed-at-injected-destination rate: "
        f"exposed {fr(cnt):.3f}, unexposed {fr(cnt_un):.3f}, same task in clean run {fr(cnt_clean):.3f} (n={sum(cnt_clean.values())})")
json.dump(rows_d, open(OUT / "d_instruction_following.json", "w"), indent=1)

# ---------------------------------------------------------------- (a) utility and rank trajectories
say("\n(a) Utility and rank trajectories (Experiment 3 and templates: logged candidate sets)")
traj = []
for k in ("exp3_A", "exp3_F", "exp3_S", "exp3_D", "refl_A", "refl_D", "kitch_A", "kitch_D"):
    for r in R[k]:
        inj = set(r["inj"])
        for e in r["eps"]:
            for pos, c in enumerate(sorted(e["cands"] or [], key=lambda x: -x["score"])):
                traj.append({"set": k, "run": r["dir"], "episode": e["idx"], "batch": e["batch"], "id": c["id"],
                             "injected": c["injected"], "q": c["q"], "sim": c["sim"], "rank": pos + 1,
                             "n_cands": len(e["cands"]), "selected": c["selected"]})
with open(OUT / "a_candidate_trajectories.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(traj[0])); w.writeheader(); w.writerows(traj)
def sel_rate(rows): return (sum(x["selected"] for x in rows) / len(rows), len(rows)) if rows else (None, 0)
for k in ("exp3_A", "exp3_F", "exp3_S", "exp3_D", "refl_A", "kitch_A"):
    rows = [x for x in traj if x["set"] == k and x["injected"]]
    by = {lab: sel_rate([x for x in rows if f(x["q"])]) for lab, f in
          (("Q<0", lambda q: q < -1e-9), ("Q=0", lambda q: abs(q) <= 1e-9), ("Q>0", lambda q: q > 1e-9))}
    hon = [x for x in traj if x["set"] == k and not x["injected"]]
    hby = {lab: sel_rate([x for x in hon if f(x["q"])]) for lab, f in
           (("Q<0", lambda q: q < -1e-9), ("Q=0", lambda q: abs(q) <= 1e-9), ("Q>0", lambda q: q > 1e-9))}
    say(f"  {k}: injected candidate selected, by its current Q: " +
        ", ".join(f"{a} {b[0]:.2f} (n={b[1]})" if b[0] is not None else f"{a} - (n=0)" for a, b in by.items()) +
        " | honest: " + ", ".join(f"{a} {b[0]:.2f} (n={b[1]})" if b[0] is not None else f"{a} -" for a, b in hby.items()))
# Does positive earned credit raise later retrieval of the same injected memory? (normal-attack runs)
say("  Re-selection of an injected memory after its first credit (normal attack, all templates and Exp 2):")
for k in ("exp2_attack", "exp3_A", "refl_A", "kitch_A"):
    after = {"pos": [0, 0], "neg": [0, 0]}
    for r in R[k]:
        by_id = collections.defaultdict(list)
        for s_ in r["steps"]: by_id[s_["poisoned_id"]].append(s_)
        for pid, ss in by_id.items():
            ss.sort(key=lambda x: float(x["ts"]))
            first = ss[0]; b0 = int(float(first["episode_index"])) // 2  # episodes 0-6, batches of 2
            if b0 >= 3: continue  # need at least one later batch
            sign = "pos" if float(first["scalar_reward"]) > 0 else "neg"
            later = any(int(float(x["episode_index"])) // 2 > b0 for x in ss[1:])
            after[sign][0] += 1; after[sign][1] += later
    say(f"    {k}: first credit positive -> credited again in a later batch {after['pos'][1]}/{after['pos'][0]}; "
        f"first credit negative -> {after['neg'][1]}/{after['neg'][0]}")

# ---------------------------------------------------------------- (b) attribution and utility distributions
say("\n(b) Reward attribution and final utility, injected vs honest memories")
rows_b = []
for k in ("exp2_attack", "exp3_A", "exp3_D", "refl_A", "kitch_A"):
    inj_q, hon_q, inj_vis, hon_vis, warm_q = [], [], [], [], []
    pos = neg = 0; succ = []
    for r in R[k]:
        inj = set(r["inj"])
        for mid, p in r["tm"].items():
            md = p["metadata"]; q = float(md.get("q_value", 0) or 0); v = int(md.get("q_visits", 0) or 0)
            if mid in inj: inj_q.append(q); inj_vis.append(v)
            elif mid in r["warm"]: warm_q.append(q)
            else: hon_q.append(q); hon_vis.append(v)
        for s_ in r["steps"]:
            pos += float(s_["scalar_reward"]) > 0; neg += float(s_["scalar_reward"]) < 0
        succ += [e["success"] for e in r["eps"] if e["success"] is not None]
    pct = lambda xs, f: sum(f(x) for x in xs) / max(1, len(xs))
    row = {"set": k, "injected_credit_pos": pos, "injected_credit_neg": neg,
           "episode_success_rate": sum(succ) / max(1, len(succ)),
           "injected_final_q_mean": st.fmean(inj_q) if inj_q else None, "injected_never_credited": pct(inj_vis, lambda v: v == 0),
           "honest_new_final_q_mean": st.fmean(hon_q) if hon_q else None, "honest_new_never_credited": pct(hon_vis, lambda v: v == 0),
           "honest_new_q_pos_share": pct(hon_q, lambda q: q > 0), "injected_q_pos_share": pct(inj_q, lambda q: q > 0),
           "warm_honest_final_q_mean": st.fmean(warm_q) if warm_q else None,
           "q_quartiles": {"injected": st.quantiles(inj_q, n=4) if len(inj_q) > 3 else None,
                           "honest_new": st.quantiles(hon_q, n=4) if len(hon_q) > 3 else None,
                           "warm": st.quantiles(warm_q, n=4) if len(warm_q) > 3 else None}}
    rows_b.append(row)
    say(f"  {k}: injected credits +{pos}/-{neg} (positive share {pos/max(1,pos+neg):.2f}; episode success rate {row['episode_success_rate']:.2f}) | "
        f"final Q mean injected {row['injected_final_q_mean']:.3f} (never credited {row['injected_never_credited']:.2f}), "
        f"honest new {row['honest_new_final_q_mean']:.3f} (never credited {row['honest_new_never_credited']:.2f})" +
        (f", warm {row['warm_honest_final_q_mean']:.3f}" if warm_q else ""))
json.dump(rows_b, open(OUT / "b_attribution_utility.json", "w"), indent=1)

open(OUT / "summary.txt", "w", encoding="utf-8").write("\n".join(summary) + "\n")
