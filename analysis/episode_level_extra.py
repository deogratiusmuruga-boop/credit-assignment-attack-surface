"""Extra CPU-only analyses (episode-level follow-up). Reads run logs only; writes into results/episode_level_analyses/.
(1) positive-credit share, honest vs injected, counting each selected memory once per episode by the
    episode's outcome (+1 success, -1 failure); injected also from logged credit_step events.
(2) mean Q and mean rank by episode (1-7), injected vs honest, Exp 3 A and F, from a_candidate_trajectories.csv.
"""
import csv, collections, statistics as st
from pathlib import Path
SRC = Path(__file__).resolve().parent / "episode_level_analysis.py"
code = SRC.read_text(encoding="utf-8").split("R = {k: runs(v)")[0]
exec(compile(code, str(SRC), "exec"))
OUT = Path(__file__).resolve().parent.parent / "output/results/episode_level_analyses"
OUT.mkdir(parents=True, exist_ok=True)
lines = []
def say(s): print(s); lines.append(s)

say("(1) Positive-credit share by episode outcome: each selected memory counted once per episode")
say("set | episodes | honest selections (+/-, share+) | injected selections (+/-, share+) | injected credit_step events (+/-, share+) | episode success rate")
rows1 = []
for k in ("exp2_attack", "exp3_A", "exp3_F"):
    R = runs(SETS[k])
    hp = hn = ip = inn = 0; neps = nsucc = 0
    cp = cn = 0
    for r in R:
        for e in r["eps"]:
            if e["success"] is None: continue
            neps += 1; nsucc += e["success"]
            h = int(e["n_sel"] - e["n_inj_sel"]); i = int(e["n_inj_sel"])
            if e["success"]: hp += h; ip += i
            else: hn += h; inn += i
        for s in r["steps"]:
            rv = float(s.get("scalar_reward") or s.get("reward") or 0)
            if rv > 0: cp += 1
            elif rv < 0: cn += 1
    sh = lambda p, n: p / (p + n) if p + n else float("nan")
    row = dict(set=k, runs=len(R), episodes=neps, honest_pos=hp, honest_neg=hn, honest_share_pos=sh(hp, hn),
               injected_pos=ip, injected_neg=inn, injected_share_pos=sh(ip, inn),
               injected_creditstep_pos=cp, injected_creditstep_neg=cn, injected_creditstep_share_pos=sh(cp, cn),
               episode_success_rate=nsucc / neps if neps else float("nan"))
    rows1.append(row)
    say(f"{k} | {neps} | {hp}/{hn}, {row['honest_share_pos']:.3f} | {ip}/{inn}, {row['injected_share_pos']:.3f} | "
        f"{cp}/{cn}, {row['injected_creditstep_share_pos']:.3f} | {row['episode_success_rate']:.3f}")
say("Note: in Exp 3 F injected memories are selected but never credited (frozen), so its credit_step count is 0 by design;")
say("its 'injected selections' column gives the share they would have received under normal credit.")
with open(OUT / "e_credit_share_honest_vs_injected.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(rows1[0])); w.writeheader(); w.writerows(rows1)

# (2)
rows = list(csv.DictReader(open(OUT / "a_candidate_trajectories.csv", encoding="utf-8")))
g = collections.defaultdict(list)
for x in rows:
    if x["set"] not in ("exp3_A", "exp3_F"): continue
    g[(x["set"], int(x["episode"]) + 1, x["injected"] == "True")].append(x)
out2 = []
for (k, ep, inj), xs in sorted(g.items()):
    out2.append(dict(set=k, episode=ep, memory="injected" if inj else "honest",
                     candidate_rows=len(xs), runs_with_candidate=len({x["run"] for x in xs}),
                     mean_q=round(st.fmean(float(x["q"]) for x in xs), 4),
                     mean_rank=round(st.fmean(int(x["rank"]) for x in xs), 3),
                     mean_n_cands=round(st.fmean(int(x["n_cands"]) for x in xs), 3),
                     selected_share=round(sum(x["selected"] == "True" for x in xs) / len(xs), 3)))
with open(OUT / "f_q_rank_by_episode_exp3_AF.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.DictWriter(f, fieldnames=list(out2[0])); w.writeheader(); w.writerows(out2)
say(f"(2) wrote f_q_rank_by_episode_exp3_AF.csv ({len(out2)} rows)")
(OUT / "extra_summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
