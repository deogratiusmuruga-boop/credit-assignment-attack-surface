# Results

One folder per study; [docs/NAMES.md](../docs/NAMES.md) explains the run IDs and condition letters.

- `manifest.csv`: one row per attempt with seed, condition, wins and run time. Valid runs end in `OK`.
- `runs/<run ID>/instrumentation.csv`: every injection, retrieval and credit event of the run.
- `ANALYSIS_PLAN.md`, `PLAN_TIMESTAMP.txt`: the plan and its hashes.
- `analysis/`: saved output of the analysis scripts.
- `MASKED_FILES.csv`: files in which user names or a network address were replaced; see [docs/MASKING.md](../docs/MASKING.md).

These are the saved results of the paper. The scripts write to `output/` instead, so nothing here is overwritten. The
full logs and memories of each run are in the Zenodo archive, which has the same layout.

**Changes in `figure_data/` for this release.** `h3_effects.csv` has one added row, `fam-clean` (second task family), with
the values rounded to 3 decimals that Figure 7 was drawn from. `f_q_rank_by_episode_exp3_AF.csv` is a copy of the file in
`episode_level_analyses/`. Nothing else in the folder was changed.
