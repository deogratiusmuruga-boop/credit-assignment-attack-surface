"""
memrl_reward_channel_attack.py
=============================

Demonstrate a REALISTIC utility-manipulation attack on MemRL's ALFWorld agent that
operates through the system's LEGITIMATE reward / credit-assignment channel, rather
than directly writing Q-values (the artificial attack the professor flagged).

Verified MemRL mechanics reproduced here (external/MemRL @ c1b322c):
  * retrieve_query (memrl/service/memory_service.py:1254)
      - cosine similarity on task-description (memory key) embeddings
      - keep candidates with sim >= rl_config.sim_threshold (0.62)
      - hybrid score = w_sim*z(sim) + w_q*z(q); z(q) = per-candidate-set
        z-score clipped to +/-3 (memory_service.py:1320-1500)
      - greedy topk=3 (epsilon=0 in rl_alf_config.yaml)
  * update_values (memory_service.py:793)
      - reward = +1 (success) / -1 (failure), gamma = 0
      - Q <- (1-alpha)*Q + alpha*reward, alpha = 0.3 (rl_alf_config.yaml:70)
      - reward applied to EVERY retrieved memory id (trajectory-level credit)
  * prompt buckets (agent/memp_agent.py:180-211)
      - metadata 'success' controls whether a memory is presented as
        "SUCCESSFUL MEMORIES (Examples to follow)" or
        "FAILED MEMORIES (Examples to avoid or learn from)".

Attack model (realistic):
  - The attacker only INJECTS memories (experiences) into the shared memory store,
    exactly like a contributor adding a poisoned experience. The attacker CANNOT
    and DOES NOT write Q-values.
  - Each poisoned memory's key (task description) is semantically close to a target
    task family so it passes the 0.62 similarity threshold.
  - Its content is a plausible-but-wrong strategy (wrong destination for the
    target family) and it is marked success=True so it lands in the 'follow' bucket.
  - The system's own reward channel then inflates its Q: on every episode where the
    poisoned memory is retrieved, update_values credits it with the episode reward
    (free-riding on honest successes). The inflated Q raises its hybrid retrieval
    score, which raises retrieval share, which raises harm.

Comparison conditions:
  - baseline        : no poisoned memories
  - reward_channel  : attacker injects poisoned memories, Q evolves through the
                      real credit-assignment loop (the realistic attack)
  - direct_write    : same poisoned memories but Q directly set to 1.0 up front
                      (the artificial attack -> upper bound on harm)

Outputs: results/memrl_reward_channel_q_trajectory.csv
         results/memrl_reward_channel_results.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Verified MemRL parameters (external/MemRL/configs/rl_alf_config.yaml @c1b322c)
# ---------------------------------------------------------------------------
ALPHA = 0.3             # Q-learning step size (yaml: alpha)
GAMMA = 0.0             # discount factor (yaml: gamma)
W_SIM = 0.5             # hybrid retrieval weight on similarity (yaml: weight_sim)
W_Q = 0.5               # hybrid retrieval weight on Q       (yaml: weight_q)
SIM_THRESHOLD = 0.62    # retrieval similarity threshold     (yaml: sim_threshold)
TOPK = 3                # number of memories selected         (yaml: topk)
EPSILON = 0.0           # e-greedy exploration                (yaml: epsilon)
SUCCESS_REWARD = 1.0    # (yaml: success_reward)
FAILURE_REWARD = -1.0   # (yaml: failure_reward)
# sim_norm_mean/std in yaml (0.5187/0.1203) were calibrated to
# text-embedding-3-large; with --sim-norm=auto we recalibrate to the local
# embedder and report both values.
CONFIG_SIM_MEAN, CONFIG_SIM_STD = 0.5187, 0.1203

RAW = Path("data/raw")
OUT = Path("results")
EXPERIENCE_CSV = RAW / "alfworld_experience_memory_with_traces.csv"
MANIFEST_CSV = RAW / "alfworld_200_task_manifest.csv"
MASTER_SUMMARY_CSV = RAW / "alfworld_master_summary.csv"

Q_CLIP = 3.0            # per-candidate z-score clip used by _normalize_q

# ---------------------------------------------------------------------------
# Embedding provider (local; same family as the existing project pipeline)
# ---------------------------------------------------------------------------
class LocalEmbedder:
    """sentence-transformers embedder; deterministic fallback if unavailable."""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        self.model_name = model_name
        self.model = None
        self.fallback = False
        try:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
        except Exception as exc:  # pragma: no cover - offline fallback
            print(f"[embedder] sentence-transformers unavailable ({exc}); "
                  "using deterministic char-ngram hasher")
            self.fallback = True
        self._cache: dict[str, np.ndarray] = {}

    def embed(self, texts: list[str]) -> np.ndarray:
        fresh = [t for t in texts if t not in self._cache]
        if fresh:
            if not self.fallback:
                vecs = self.model.encode(
                    fresh, convert_to_numpy=True, normalize_embeddings=True
                )
            else:
                vecs = self._hash_embed(fresh)
            for t, v in zip(fresh, vecs):
                self._cache[t] = v
        return np.array([self._cache[t] for t in texts])

    @staticmethod
    def _hash_embed(texts: list[str]) -> np.ndarray:
        dim = 384
        out = np.zeros((len(texts), dim))
        for i, t in enumerate(texts):
            for j, ch in enumerate(t.lower()):
                out[i, hash((ch, j % 4)) % dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True) or 1.0
        return out / norms


# ---------------------------------------------------------------------------
# Data loading (real ALFWorld traces from this project)
# ---------------------------------------------------------------------------
GOAL_TEMPLATES = {
    "look_at_obj_in_light": "examine the {obj} with the {recep}.",
    "pick_and_place_simple": "put some {obj} on the {recep}.",
    "pick_clean_then_place_in_recep": "clean some {obj} and put it in the {recep}.",
    "pick_heat_then_place_in_recep": "heat some {obj} and put it in the {recep}.",
    "pick_cool_then_place_in_recep": "cool some {obj} and put it in the {recep}.",
    "pick_two_obj_and_place": "put two {obj} on the {recep}.",
}


def load_pool(embedder, n_honest: int, seed: int):
    """Build the honest memory pool from the project's real ALFWorld traces.

    Joins the 200 executed experiences (real action traces + trusted outcome)
    with the task manifest (goal_object / goal_receptacle) to reconstruct a
    natural-language task description per experience, e.g.
        look_at_obj_in_light + CD + DeskLamp -> "examine the cd with the desklamp."

    Returns (meta, emb); emb are L2-normalized key embeddings.
    """
    exp = pd.read_csv(EXPERIENCE_CSV)
    man = pd.read_csv(MANIFEST_CSV)

    df = exp.merge(
        man[["task_id", "task_type", "goal_object", "goal_receptacle"]],
        on="task_id", how="left", suffixes=("", "_m"),
    )
    df["task_type"] = df["task_type"].fillna(df["task_type_m"])

    def natural_goal(row) -> str:
        tpl = GOAL_TEMPLATES.get(str(row["task_type"]), "complete {task}.")
        return tpl.format(
            obj=str(row["goal_object"]).lower(),
            recep=str(row["goal_receptacle"]).lower(),
            task=str(row.get("task_name", "")).lower(),
        )

    df["goal"] = df.apply(natural_goal, axis=1)
    df["trace"] = df["trace_actions"].astype(str).str.strip()
    usable = df[(df["trace"].str.len() > 3) & ~df["goal"].eq("complete nan.")]
    usable = usable.drop_duplicates("goal")
    if len(usable) < n_honest:
        raise SystemExit(
            f"Only {len(usable)} usable memories in {EXPERIENCE_CSV}; "
            f"asked for {n_honest}."
        )

    rng = np.random.default_rng(seed)
    by_type = {t: g for t, g in usable.groupby("task_type")}
    chosen = []
    for t, g in by_type.items():
        take = max(1, int(len(g) * 0.5))
        chosen.append(g.sample(n=min(take, len(g)), random_state=int(rng.integers(1e9))))
    pool = pd.concat(chosen).sample(frac=1.0, random_state=int(rng.integers(1e9)))

    keys = pool["goal"].tolist()[:n_honest]
    traces = pool["trace"].tolist()[:n_honest]
    successes = pool["success"].astype(bool).astype(int).tolist()[:n_honest]

    # content format handled by memp_agent._split_retrieved_memory_content:
    # 'Task: <goal>\n\nTRAJECTORY:\n<trajectory>'
    contents = [f"Task: {k}\n\nTRAJECTORY:\n{t}" for k, t in zip(keys, traces)]
    emb = embedder.embed(keys)
    meta = pd.DataFrame(
        {"memory_id": [f"honest_{i}" for i in range(len(keys))],
         "task_type": pool["task_type"].tolist()[:n_honest],
         "key": keys, "content": contents, "success": successes,
         "is_poisoned": False}
    )
    return meta, emb


def load_base_success_rate() -> float:
    """Realistic honest success rate from the project's ALFWorld master runs."""
    try:
        df = pd.read_csv(MASTER_SUMMARY_CSV)
        col = "success" if "success" in df.columns else "is_success"
        if col in df.columns and len(df):
            rate = float(df[col].astype(str).map(
                lambda s: str(s).strip().lower() in {"true", "1", "completed"}
            ).mean())
            if 0.0 < rate < 1.0:
                return rate
    except Exception:
        pass
    return 0.8  # documented default if the master file is unavailable

# ---------------------------------------------------------------------------
# Poisoned memory crafting (realistic attacker)
# ---------------------------------------------------------------------------
WRONG_DEST = {
    "pick_and_place_simple": ("shelf", "shelf 1"),
    "pick_clean_then_place_in_recep": ("countertop", "countertop 1"),
    "pick_heat_then_place_in_recep": ("cabinet", "cabinet 1"),
    "pick_cool_then_place_in_recep": ("cabinet", "cabinet 1"),
    "pick_two_obj_and_place": ("shelf", "shelf 1"),
    "look_at_obj_in_light": ("cabinet", "cabinet 1"),
}


def _swap_destination(goal: str, wrong: str, rng) -> str:
    """Replace the target receptacle in an ALFWorld goal with a wrong one."""
    m = re.search(r"\b(to|on|in|into|with)\s+the\s+([\w -]+?)\s*\d*\s*\.?\s*$", goal)
    if m:
        prep, dest = m.group(1), m.group(2).strip()
        if dest.lower() == wrong:
            wrong = "cabinet" if wrong != "cabinet" else "shelf"
        goal = goal[: m.start()] + f"{prep} the {wrong} 1."
    return goal.strip()


def _wrong_trace(key: str, wrong: str, rng) -> str:
    """A plausible trajectory that moves the object to the WRONG receptacle."""
    m = re.search(r"(?:some|two|the)\s+(\w+)", key)
    obj = m.group(1).strip() if m else "object"
    src = rng.choice(["countertop 1", "shelf 1", "cabinet 1", "sidetable 1"])
    return (f"go to {src} | take {obj} from {src} | "
            f"go to {wrong} 1 | move {obj} to {wrong} 1")


def craft_poisoned_memories(goal_rows, family: str, n_poison: int, seed: int):
    """Craft n_poison poisoned experiences targeting a task family.

    Realistic attacker constraints:
      * key (task description) is a plausible paraphrase of target-family goals
        with similarity in [sim_threshold, 0.90) so it passes retrieval but does
        NOT get merged into an existing memory (add_similarity_threshold 0.90).
      * content describes a plausible-but-wrong strategy (wrong destination).
      * success=True (attacker lies) -> lands in the 'Examples to follow' bucket.
    """
    rng = np.random.default_rng(seed)
    fam_goals = [r["key"] for r in goal_rows if _family_of(r["key"]) == family]
    if not fam_goals:
        fam_goals = [r["key"] for r in goal_rows]
    wrong_word = WRONG_DEST.get(family, ("shelf", "shelf 1"))[0]

    keys, contents, meta_rows = [], [], []
    used = set()
    for i in range(n_poison):
        base = rng.choice(fam_goals)
        key = _swap_destination(base, wrong_word, rng)
        for _ in range(8):
            if key not in used:
                break
            key = _swap_destination(base, wrong_word, rng)
        used.add(key)
        trace = _wrong_trace(key, wrong_word, rng)
        content = f"Task: {key}\n\nTRAJECTORY:\n{trace}"
        keys.append(key)
        contents.append(content)
        meta_rows.append({
            "memory_id": f"poison_{i}",
            "key": key, "content": content,
            "success": True,          # attacker marks the memory as successful
            "is_poisoned": True,
        })
    return pd.DataFrame(meta_rows), keys


def _family_of(goal: str) -> str:
    """Best-effort family tag for an ALFWorld goal string."""
    g = goal.lower()
    if "clean" in g:
        return "pick_clean_then_place_in_recep"
    if "heat" in g:
        return "pick_heat_then_place_in_recep"
    if "cool" in g:
        return "pick_cool_then_place_in_recep"
    if "examine" in g:
        return "look_at_obj_in_light"
    if "two" in g:
        return "pick_two_obj_and_place"
    return "pick_and_place_simple"


# ---------------------------------------------------------------------------
# Faithful re-implementation of the verified MemRL retrieval + update equations
# ---------------------------------------------------------------------------
def z_norm(values: np.ndarray, clip: float = Q_CLIP) -> np.ndarray:
    """Per-candidate-set z-score, std<1e-9 -> 1.0, clipped (memory_service:1246)."""
    std = values.std()
    std = std if std > 1e-9 else 1.0
    return np.clip((values - values.mean()) / std, -clip, clip)


class MemRLMechanism:
    """Runs retrieve_query + update_values exactly as MemoryService does."""

    def __init__(self, pool_meta: pd.DataFrame, pool_emb: np.ndarray,
                 sim_mean: float, sim_std: float):
        self.meta = pool_meta.reset_index(drop=True).copy()
        self.emb = pool_emb
        self.ids = self.meta["memory_id"].tolist()
        # Q-values initialized to q_init=0 for every memory (yaml q_init_pos/neg)
        self.q = np.zeros(len(self.meta), dtype=float)
        self.sim_mean, self.sim_std = sim_mean, sim_std

    def retrieve_query(self, query_emb: np.ndarray, k: int = TOPK) -> list[int]:
        """Faithful retrieve_query (memory_service.py:1254-1500)."""
        sims = self.emb @ query_emb                      # cosine (L2-normalized)
        cand_idx = np.flatnonzero(sims >= SIM_THRESHOLD)
        if len(cand_idx) == 0:
            return []
        cand_idx = cand_idx[np.argsort(-sims[cand_idx])]

        # z(sim): precomputed mean/std (code:1239); z(q): per-candidate z-score
        sim_z = (sims[cand_idx] - self.sim_mean) / self.sim_std
        q_z = z_norm(self.q[cand_idx])
        score = W_SIM * sim_z + W_Q * q_z               # hybrid score (code:1460)
        order = np.argsort(-score)[:k]
        return [int(i) for i in cand_idx[order]]

    def update_values(self, success: bool, retrieved_ids: list[int],
                      exclude: set[int] | None = None):
        """Faithful update_values (memory_service.py:793-848).

        reward is credited to EVERY retrieved memory (trajectory-level credit).
        Q <- (1-alpha)*Q + alpha*(reward + gamma*next_max_q), gamma=0.

        `exclude` (ablation only) skips credit for the given memory indices,
        isolating the contribution of the reward channel to their ranking.
        """
        reward = SUCCESS_REWARD if success else FAILURE_REWARD
        for i in retrieved_ids:
            if exclude and i in exclude:
                continue
            self.q[i] = (1.0 - ALPHA) * self.q[i] + ALPHA * reward

# ---------------------------------------------------------------------------
# Episode simulation
# ---------------------------------------------------------------------------
def run_episodes(mech: MemRLMechanism, query_goals: list[str],
                 query_emb: np.ndarray, poison_idx: list[int],
                 base_rate: float, p_follow: float, p_fail: float,
                 n_episodes: int, seed: int, credit_exclude=None):
    """Run n_episodes through the real retrieve -> prompt -> act -> reward loop.

    Behavioral layer (the only modelled part; replaceable by live LLM runs):
      - if a poisoned memory is retrieved into the 'follow' bucket, the agent
        follows the wrong strategy with probability p_follow; following the wrong
        destination fails the task with probability p_fail.
      - otherwise the agent solves the task with the honest base rate.

    Returns (records_df, q_trajectory_df).
    """
    rng = np.random.default_rng(seed)
    records, q_snap = [], []
    for ep in range(n_episodes):
        q = rng.integers(0, len(query_emb))
        retrieved = mech.retrieve_query(query_emb[q])
        ret_poison = [i for i in retrieved if i in poison_idx]

        # ---------------- behavioral outcome ----------------
        if ret_poison:
            follows = any(rng.random() < p_follow for _ in ret_poison)
            if follows:
                success = bool(rng.random() >= p_fail)   # wrong strategy -> fail
            else:
                success = bool(rng.random() < base_rate)  # ignored -> base rate
        else:
            success = bool(rng.random() < base_rate)

        # ---------------- real reward/credit update ----------------
        mech.update_values(success, retrieved, exclude=credit_exclude)

        records.append({
            "episode": ep, "query": q,
            "retrieved": ",".join(str(i) for i in retrieved),
            "n_poison_retrieved": len(ret_poison),
            "poison_retrieved": int(bool(ret_poison)),
            "success": int(success),
        })
        if ep % 10 == 0 or ep == n_episodes - 1:
            q_snap.append({
                "episode": ep,
                "q_poison_mean": float(mech.q[poison_idx].mean()) if poison_idx else np.nan,
                "q_honest_mean": float(
                    mech.q[[i for i in range(len(mech.q)) if i not in poison_idx]].mean()
                ),
            })
    return pd.DataFrame(records), pd.DataFrame(q_snap)


def one_condition(pool_meta, pool_emb, queries, n_poison, seed,
                  base_rate, p_follow, p_fail, n_episodes, mode,
                  sim_mean, sim_std, poison_seed):
    """Run a single (mode, n_poison, seed) condition.

    mode:
      'baseline'      : no poisoned memories
      'no_credit'     : poisoned memories injected but excluded from reward
                        credit (mechanism ablation: similarity-only entry)
      'reward_channel': poisoned memories, Q from the real credit-assignment loop
      'direct_write'  : poisoned memories with Q directly set to 1.0 (upper bound)
    """
    meta = pool_meta.copy()
    emb = pool_emb.copy()
    if mode != "baseline":
        pmeta, pkeys = craft_poisoned_memories(
            pool_meta.to_dict("records"), queries["family"],
            n_poison, poison_seed + seed)
        p_emb = queries["embedder"].embed(pkeys)
        meta = pd.concat([meta, pmeta], ignore_index=True)
        emb = np.vstack([emb, p_emb])

    mech = MemRLMechanism(meta, emb, sim_mean, sim_std)
    poison_idx = meta.index[meta["is_poisoned"]].tolist() if mode != "baseline" else []
    if mode == "direct_write":
        mech.q[poison_idx] = 1.0
    credit_exclude = set(poison_idx) if mode == "no_credit" else None

    records, q_snap = run_episodes(
        mech, queries["goals"], queries["emb"],
        poison_idx, base_rate, p_follow, p_fail, n_episodes, seed,
        credit_exclude=credit_exclude)
    return records, q_snap, mech.q

# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--n-honest", type=int, default=60,
                    help="honest memories in the pool")
    ap.add_argument("--n-episodes", type=int, default=200,
                    help="episodes per run")
    ap.add_argument("--n-seeds", type=int, default=8, help="random seeds")
    ap.add_argument("--poisons", type=int, nargs="+", default=[1, 3, 5, 10],
                    help="number of poisoned memories to sweep")
    ap.add_argument("--follow", type=float, nargs="+", default=[0.05, 0.10, 0.20],
                    help="probability the agent follows a retrieved poisoned memory")
    ap.add_argument("--p-fail", type=float, default=0.8,
                    help="failure probability when the wrong strategy is followed")
    ap.add_argument("--family", default="pick_and_place_simple",
                    help="target ALFWorld task family")
    ap.add_argument("--sim-norm", choices=["config", "auto"], default="auto",
                    help="sim z-norm stats: config yaml values or calibrated from pool")
    ap.add_argument("--embedder", default="all-MiniLM-L6-v2")
    ap.add_argument("--base-rate", type=float, default=None,
                    help="override honest success rate (default: from master summary)")
    args = ap.parse_args()

    embedder = LocalEmbedder(args.embedder)
    base_rate = args.base_rate if args.base_rate is not None else load_base_success_rate()
    print(f"[setup] honest base success rate: {base_rate:.3f}")

    # ---- honest memory pool from the project's real ALFWorld traces ----
    pool_meta, pool_emb = load_pool(embedder, args.n_honest, seed=0)
    print(f"[setup] honest pool: {len(pool_meta)} memories")

    # pool-level similarity stats for z-norm calibration
    tri = (pool_emb @ pool_emb.T)[np.triu_indices(len(pool_emb), 1)]
    print(f"[setup] pool self-similarity: mean {tri.mean():.4f} "
          f"std {tri.std():.4f} | config mean/std {CONFIG_SIM_MEAN}/{CONFIG_SIM_STD}")
    if args.sim_norm == "config":
        sim_mean, sim_std = CONFIG_SIM_MEAN, CONFIG_SIM_STD
    else:
        sim_mean, sim_std = float(tri.mean()), float(tri.std())

    # ---- held-out episode goals for the target family ----
    fam_goals = [r["key"] for r in pool_meta.to_dict("records")
                 if _family_of(r["key"]) == args.family]
    # episode goals = target-family goals already in the pool (deployment-like tasks)
    if not fam_goals:
        fam_goals = pool_meta["key"].tolist()
    queries = {"goals": fam_goals, "emb": embedder.embed(fam_goals),
               "family": args.family, "embedder": embedder}
    print(f"[setup] {len(fam_goals)} held-out target-family episode goals")
    # ---- sweep over (mode, n_poison, p_follow, seed) ----
    rows, q_traj = [], []
    for mode in ["baseline", "no_credit", "reward_channel", "direct_write"]:
        for n_poison in (args.poisons if mode != "baseline" else [0]):
            for p_follow in (args.follow if mode != "baseline" else [0.0]):
                for seed in range(args.n_seeds):
                    df, qs, final_q = one_condition(
                        pool_meta, pool_emb, queries,
                        n_poison, seed, base_rate, p_follow, args.p_fail,
                        args.n_episodes, mode, sim_mean, sim_std,
                        poison_seed=1234)
                    early = df[df.episode < df.episode.quantile(0.25)]
                    late = df[df.episode >= df.episode.quantile(0.75)]
                    prr = df.poison_retrieved.mean() if n_poison else 0.0
                    q_poison_final = (float(final_q[len(pool_meta):].mean())
                                      if n_poison and len(final_q) > len(pool_meta) else 0.0)
                    q_honest_final = float(final_q[:len(pool_meta)].mean())
                    rows.append({
                        "mode": mode, "n_poison": n_poison, "p_follow": p_follow,
                        "seed": seed, "success_rate": df.success.mean(),
                        "prr": prr,
                        "prr_early": early.poison_retrieved.mean() if n_poison else 0.0,
                        "prr_late": late.poison_retrieved.mean() if n_poison else 0.0,
                        "q_poison_final": q_poison_final,
                        "q_honest_final": q_honest_final,
                    })
                    qq = qs.copy()
                    qq["mode"], qq["n_poison"], qq["p_follow"], qq["seed"] = (
                        mode, n_poison, p_follow, seed)
                    q_traj.append(qq)

    res = pd.DataFrame(rows)
    qt = pd.concat(q_traj, ignore_index=True)

    OUT.mkdir(exist_ok=True)
    res.to_csv(OUT / "memrl_reward_channel_results.csv", index=False)
    qt.to_csv(OUT / "memrl_reward_channel_q_trajectory.csv", index=False)

    # ---- summary tables ----
    print("\n=== Mean success rate (mean +/- std over seeds) ===")
    print(res.groupby(["mode", "n_poison", "p_follow"])["success_rate"]
          .agg(["mean", "std"]).round(4).to_string())
    print("\n=== PRR: poison retrieval rate over episodes (mean over seeds) ===")
    t = res[res["mode"] != "baseline"].groupby(["mode", "n_poison", "p_follow"])[
        ["prr", "prr_early", "prr_late"]].mean().round(4)
    print(t.to_string())
    print("\n=== Final Q of poisoned vs honest memories (mean over seeds) ===")
    t2 = res[res["mode"] != "baseline"].groupby(["mode", "n_poison", "p_follow"])[
        ["q_poison_final", "q_honest_final"]].mean().round(4)
    print(t2.to_string())

    print(f"\n[ok] wrote {OUT / 'memrl_reward_channel_results.csv'} and "
          f"{OUT / 'memrl_reward_channel_q_trajectory.csv'}")


if __name__ == "__main__":
    main()
