# Credit Assignment as an Attack Surface in Value-Ranked Memory for Self-Improving LLM Agents: A Mechanism-Level Security Analysis

Deogratius Muruga, KyungHo Yu and Pankoo Kim

This repository holds the code, settings, analysis plans and main results of the paper.

## Summary

Some LLM agents improve by storing their past experience as memories. **Value-ranked** agents choose which memories to
use by similarity to the current task and by a learned **utility** Q. After each task, every memory that was used gets
the same reward, which changes its utility. This raises a security question: if an attacker can add a few misleading
memories, will the agent's own reward credit push them into more tasks?

We tested this with MemRL, a value-ranked memory system, on household tasks in the text environment ALFWorld. We
measured **exposure**: the share of episodes in which an injected memory entered the agent's context. Freezing the
utility of the injected memories did not change exposure, so the credit they earned gave the attacker no measurable
advantage. Writing a high utility directly into the store doubled exposure, and a simple provenance gate removed that
effect. Injected memories got in mainly because they were similar to the task.

### Main result (Experiment 3 and the provenance gate)

Each run has seven episodes and starts from a store of honest memories. There are 28 seeds per condition.

| Condition | What changes | Exposure |
|---|---|---|
| Normal attack (A) | three injected memories that earn credit normally | 0.117 |
| Frozen utility (F) | injected memories never earn credit | 0.122 |
| Similarity only (S) | utility is not used for ranking | 0.117 |
| Direct utility write (D) | injected memories start at the maximum utility, Q = 1 | **0.240** |
| Direct utility write with the provenance gate (Dp) | utility counts only for memories the agent built itself | 0.107 |

A and F are statistically equivalent within a margin of 0.05 (TOST p = 1.4 × 10⁻⁵). The same held with Llama 3.1 8B, two
other injection templates, a second task family and three other retrieval settings. Task success fell little and not
consistently.

## How the system works

![System architecture and attack pathway](docs/figure1.png)

*Figure 1 of the paper.*

1. **Store.** Each memory has a key (a task description), a text and a utility Q. The attacker adds *n* memories before
   the first episode. They tell the agent to put the object in the wrong place.
2. **Retrieval.** Keys with a cosine similarity of at least 0.62 to the task are eligible. The memories under the five
   most similar keys become candidates.
3. **Ranking.** Candidates are scored by `0.5 × similarity + 0.5 × z(Q)`, and the best three enter the agent's context.
4. **Credit.** After the episode, every retrieved memory gets the same reward r (+1 for success, -1 for failure):
   `Q ← 0.7 Q + 0.3 r`. The new Q affects later rankings.

| Mechanism | Where it is in the code |
|---|---|
| Injected memories, templates, frozen utility, direct utility write, logging of retrieval and credit | `attack/memrl_live_attack.py` |
| Goal texts of the injected memories | `attack/memrl_reward_channel_attack.py` |
| Provenance gate, second task family | `attack/attack_ext_lib.py`, run by `attack/memrl_live_attack_ext.py` |
| Similarity-only ranking | option `--weight-sim 1.0 --weight-q 0.0` of `launchers/run_cell.sh` |
| Pre-filled stores | `attack/build_prefilled_pools.py` |
| Retrieval, ranking and the utility update | MemRL, with the small changes in `patches/` |

## Repository layout

```
attack/      experiment code: injection, logging, provenance gate, pre-filled stores, archiving of runs
launchers/   one script per experiment; settings.sh holds paths and the Ollama address
analysis/    statistics, tables, figure data and figures
tests/       tests that need no language model
configs/     MemRL settings used in all experiments
patches/     our changes to MemRL (and MemRL's licence)
models/      Modelfile of the Qwen3 variant
data/raw/    list of the ALFWorld tasks from which injected memories are built
docs/        names used inside the project, masking and hashes, excluded models, Figure 1
results/     per study: plan, manifest (one row per run), event log of each run, analysis output
```

## Quick start: check the reported numbers (CPU only)

This needs Python 3.10 and no GPU, model or data download. It was tested with Python 3.10.22 on Ubuntu (WSL2).

```bash
git clone https://github.com/deogratiusmuruga-boop/credit-assignment-attack-surface.git
cd credit-assignment-attack-surface
python3.10 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python analysis/check_reported_numbers.py
```

The last command recomputes 89 numbers of the paper from the manifests and event logs in a few seconds. Each line shows
the recomputed value and the value in the paper:

```
Experiment 3 (Tables 4 and 5, Figure 5)
  ok  exposure, normal attack                                        0.117   paper 0.117
  ok  exposure, frozen utility                                       0.122   paper 0.122
  ok  exposure, direct utility write                                 0.240   paper 0.240
  ok  A - F equivalence within 0.05, TOST p                        1.4e-05   paper 1.4e-5
...
ALL VALUES MATCH THE PAPER
```

To draw the seven figures of the paper as PNG and PDF files in `output/figures/`:

```bash
python analysis/make_system_architecture.py    # Figure 1
python analysis/make_memory_eligibility.py     # Figure 2
python analysis/make_results_figures.py        # Figures 3 to 7
```

### Rerun the original analysis scripts

These scripts produced the statistics in the paper. They write to `output/` and never change `results/`.

```bash
python analysis/analyze_exploratory_study.py
python analysis/analyze_experiment2.py
python analysis/analyze_ablation.py
python analysis/analyze_experiment3.py
python analysis/analyze_experiment3_model.py --tag llama31
for b in tpl-reflection tpl-kitchen sens-g055 sens-g070 sens-k8; do python analysis/analyze_templates_sensitivity.py --block $b; done
python analysis/analyze_second_family_gate.py --block def-prov
python analysis/analyze_clean_reference_k8.py
python analysis/make_figure_data.py
python analysis/compare_with_saved.py
```

`compare_with_saved.py` compares every number with the saved results and should end with `0 different`.

### Analyses that need the full data

The full logs, memories and trajectories (1.3 GB) are on Zenodo:
[10.5281/zenodo.25711127](https://doi.org/10.5281/zenodo.25711127). Copy the archive's `results/` folder over the one in this repository. Then these also work:

```bash
python analysis/analyze_experiment1.py                    # Experiment 1, with checks of all run files
python analysis/analyze_second_family_gate.py             # both blocks, including the second task family
python analysis/episode_level_analysis.py                 # Section 4.10
python analysis/episode_level_extra.py                    # Section 4.10, run after the line above
mkdir -p output/results/sensitivity_replay
python analysis/sensitivity_replay.py output/results/sensitivity_replay/screen.json
python analysis/sensitivity_replay_normalized.py output/results/sensitivity_replay/screen_simnorm_upstream.json 0.5187 0.1203
python attack/build_prefilled_pools.py --out output/pools # rebuilds the 28 stores of Experiment 3
```

## Where each result comes from

Folders are under `results/`, scripts under `analysis/`. "Full data" means the Zenodo archive is needed.

| Paper | Script | Data |
|---|---|---|
| Figure 1 (architecture), Section 3.1 | `make_system_architecture.py` | none |
| Figure 2 (worked ranking example), Section 3.2 | `make_memory_eligibility.py` | example values in the script |
| Table 1 (credit telemetry), Section 4.2 | `analyze_experiment1.py` (full data), `check_reported_numbers.py` (event counts) | `experiment1_dose_response`, `experiment2_confirmatory` |
| Table 2, Figure 3, Sections 4.3-4.4 | `analyze_experiment1.py` (full data), `check_reported_numbers.py` | `experiment1_dose_response` |
| Table 3, Figure 4, Section 4.5 | `analyze_experiment2.py`, `analyze_exploratory_study.py` | `experiment2_confirmatory`, `exploratory_study` |
| Section 4.6, Table 5 row 1 | `analyze_ablation.py`, `check_reported_numbers.py` (equivalence test) | `empty_store_ablation`, `experiment1_dose_response` |
| Table 4, Figure 5, Table 5 row 2, Section 4.7 | `analyze_experiment3.py`, `ranking_summary.py` (candidate shares) | `experiment3_prefilled_store` |
| Section 4.8, Table 5 row 3 | `analyze_experiment3_model.py --tag llama31` | `experiment3_llama31` |
| Section 4.9, Table 5 rows 4-5 | `analyze_templates_sensitivity.py --block tpl-reflection` or `tpl-kitchen` | `templates_and_sensitivity` |
| Section 4.10, Figure 6 | `episode_level_analysis.py`, `episode_level_extra.py` (full data) | `episode_level_analyses` |
| Section 4.11, replay without a language model | `sensitivity_replay.py`, `sensitivity_replay_normalized.py` (full data) | `sensitivity_replay` |
| Table 6, Section 4.11 | `analyze_templates_sensitivity.py --block sens-g055`, `sens-g070` or `sens-k8`; `analyze_clean_reference_k8.py` | `templates_and_sensitivity`, `clean_reference_k8` |
| Table 5 row 6, Section 4.12 | `analyze_second_family_gate.py` (full data) | `second_family_and_gate` |
| Section 4.13 | `analyze_second_family_gate.py --block def-prov` | `second_family_and_gate` |

`make_results_figures.py` draws Figures 3 to 7 from `results/figure_data/`:

| Figure | Output file (PNG and PDF) | Data in `figure_data/` |
|---|---|---|
| 3 | `exp1_dose_response` | `exp1_per_run.csv` |
| 4 | `confirmatory_matched_pair` | `exp2_per_pair.csv`, `exploratory_per_pair.csv` |
| 5 | `exp3_conditions` | `exp3_per_run.csv` |
| 6 | `utility_rank_by_episode` | `f_q_rank_by_episode_exp3_AF.csv` |
| 7 | `h3_effects` | `h3_effects.csv` |

`make_figure_data.py` rebuilds these data files from the study results. These are the paper's own figure scripts; only
their input and output paths were changed. The published figures were made with a newer matplotlib (3.11.2), so small
differences in rendering are possible with the version in `requirements.txt`.

`python analysis/ranking_summary.py <study folder>` prints how often ranking had to choose and how often injected memories
were candidates. The event logs of the empty-store studies do not contain candidate sets.

## Requirements for new experiment runs

| | Used for the paper |
|---|---|
| GPU | NVIDIA RTX PRO 4000 Blackwell, 24 GB (the smallest sufficient GPU was not tested) |
| CPU and system | Intel Core Ultra 5 225; Windows 11 with Ubuntu under WSL2. The launchers are Bash scripts for Linux |
| Python | 3.10.22 in a conda environment; packages in `requirements-experiments.txt` |
| Model server | Ollama; it was running on Windows and called from WSL2 (0.40.22 is installed now; the version was not logged per run) |
| Main model | `qwen3-quiet:latest` (ID `c5de9586b392`), a local variant of Qwen3 8B, Q4_K_M |
| Second model | `llama3.1:8b` (ID `46e0c10c039e`) |
| Sentence encoder | `all-MiniLM-L6-v2`, run locally |
| Tasks | ALFWorld 0.4.2 with its `json_2.1.1` data (2.1 GB) |

## Installation for new experiment runs

Run these commands from the repository folder.

**1. Python environment.** `requirements-experiments.txt` is the full package list of the environment we used.

```bash
conda create -n memoryrl python=3.10.22
conda activate memoryrl
pip install -r requirements-experiments.txt
```

**2. MemRL at the public commit we used, with our changes.**

```bash
git clone https://github.com/MemTensor/MemRL.git external/MemRL
git -C external/MemRL checkout c1b322ca43de36ddf64c6712f89d0095bfc35ce0
git -C external/MemRL apply ../../patches/memrl_local_changes.patch
```

**3. ALFWorld data.** The download goes to `~/.cache/alfworld`. The other commands connect it to MemRL.

```bash
alfworld-download
sed -i "s#/path/to/alfworld_data#$HOME/.cache/alfworld#" external/MemRL/configs/envs/alfworld.yaml
mkdir -p external/MemRL/data/alfworld
ln -s ~/.cache/alfworld/json_2.1.1 ~/.cache/alfworld/logic ~/.cache/alfworld/detectors external/MemRL/data/alfworld/
ln -s ../../configs/alfworld/alfworld_examples.json external/MemRL/data/alfworld/
```

**4. Sentence encoder.**

```bash
hf download sentence-transformers/all-MiniLM-L6-v2 --local-dir ~/models/all-MiniLM-L6-v2
```

**5. Language models.** Run this where Ollama is installed.

```bash
ollama pull qwen3:latest
ollama create qwen3-quiet -f models/qwen3-quiet.Modelfile
ollama pull llama3.1:8b
ollama list
```

The launchers check the model ID before every run. If `ollama list` shows another ID for `qwen3-quiet`, first check that
the weights are the ones named in the Modelfile, then set `DIGEST=<your ID>` when you start a launcher.

**6. Settings.** The defaults are in `launchers/settings.sh`. Set `OLLAMA_URL`, `CONDA_ENV_DIR` or `MINILM_PATH` in the
environment if yours differ, for example `export OLLAMA_URL=http://192.0.2.1:11434`.

**7. Tests.** These need no language model.

```bash
python tests/test_attack_ext_lib.py
python tests/test_archive_run.py
python tests/test_run_cell.py
python tests/test_run_cell_ext.py
```

## Run the experiments

New runs go to `new_runs/`, so they never mix with the published results. Runs are sequential on one GPU. Times are the
sum of the measured run times on our computer.

| Experiment | Command | Runs | Time |
|---|---|---|---|
| Exploratory study | `bash launchers/run_exploratory_study.sh` | 80 | 17.4 h |
| Experiment 1 | `bash launchers/run_experiment1.sh` | 112 | 27.9 h |
| Experiment 2 | `bash launchers/run_experiment2.sh` | 120 | 23.4 h |
| Empty-store ablation | `bash launchers/run_ablation.sh` | 28 | 5.9 h |
| Experiment 3 | `bash launchers/run_experiment3.sh` | 140 | 28.3 h |
| Llama 3.1 8B | `MODEL=llama3.1:8b DIGEST=46e0c10c039e TAG=llama31 CONDS="C A F D" bash launchers/run_experiment3_model.sh` | 112 | 7.0 h |
| Reflection template | `BLOCKS=tpl-reflection bash launchers/run_templates_sensitivity.sh` | 84 | 16.0 h |
| Kitchen template | `BLOCKS=tpl-kitchen bash launchers/run_templates_sensitivity.sh` | 84 | 17.3 h |
| Threshold 0.55 | `BLOCKS=sens-g055 bash launchers/run_templates_sensitivity.sh` | 84 | 16.6 h |
| Threshold 0.70 | `BLOCKS=sens-g070 bash launchers/run_templates_sensitivity.sh` | 84 | 17.1 h |
| Eight query keys | `BLOCKS=sens-k8 bash launchers/run_templates_sensitivity.sh` | 84 | 17.9 h |
| Clean reference, eight query keys | `bash launchers/run_clean_reference_k8.sh` | 28 | 5.6 h |
| Second task family | `BLOCKS=fam-clean bash launchers/run_second_family_gate.sh` | 84 | 16.7 h |
| Provenance gate | `BLOCKS=def-prov bash launchers/run_second_family_gate.sh` | 56 | 11.3 h |

- **Check first.** `DRY_RUN=1` before a command lists the planned runs without using a model. It works for every launcher
  except the exploratory study and Experiment 2, where `SEEDS=""` only checks the setup.
- **Try one run.** `SEEDS=141 CONDS=A bash launchers/run_experiment3.sh` makes one run of about 12 minutes.
- **Resume.** Experiment 3 and all later launchers skip finished runs, so the same command continues after a stop. The
  exploratory study, Experiment 1 and Experiment 2 start new attempts instead.
- **Analyse new runs.** The scripts for Experiment 3 and later studies accept a folder, for example
  `python analysis/analyze_experiment3.py --root new_runs/experiment3_prefilled_store`. They compute effects only when all
  28 seeds are complete.

New runs will not give identical numbers. The temperature is 0, but results can still differ with the hardware and the
Ollama version.

## Data

**Zenodo: [10.5281/zenodo.25711127](https://doi.org/10.5281/zenodo.25711127).**
The archive holds the full logs, memories, utilities, embeddings and settings of every run, and the copies of the code saved at launch. It uses the same `results/` layout as this repository. ALFWorld's own data are
not included; get them from ALFWorld.

Three strings (two user names and one local network address) were replaced by placeholders in recorded files; see
[docs/MASKING.md](docs/MASKING.md). Check the files with `sha256sum -c SHA256SUMS.txt`.

**Names.** AEVM was the project's internal working name. It still appears in recorded files, such as logs, plans and
launch copies, which are kept unchanged apart from the documented masking. [docs/NAMES.md](docs/NAMES.md) links internal
names and run IDs to the paper.

## Known limitations

- The study covers one environment (ALFWorld), one memory system (MemRL), one sentence encoder and two language models.
  Injected memories targeted two of the six task families. Runs had seven episodes, so little credit could build up.
- The gate was tested against injected memories that it can recognise. An attacker who forges provenance was not tested.
- Similarity was not normalised, although MemRL's released configuration does this. Section 4.11 examines the difference.
- **Code versions.** The harness used for Experiment 3 and later studies was saved at launch. For the empty-store ablation
  the exact version was not saved, its logs do not record the frozen-utility switch, and `run_ablation.sh` was rebuilt
  from the archived runs. Their logged checks do show that injected utilities stayed at zero.
- **MemRL version.** All runs used commit `c1b322c` with local changes. Saved hashes confirm the two changed Python files
  of `memrl_local_changes.patch` for Experiment 3 and Llama 3.1. For Experiment 2, the ablation and the later studies the
  version is inferred from file dates. The exploratory study and Experiment 1 probably used `memrl_changes_early.patch`.
  Both versions have the same memory service, which does retrieval and utility updates.
- The analysis plans are local, time-stamped files, not public preregistrations.
- The setup on a new computer has not been tested from start to finish.

## Responsible use

This code is for research on the security of agent memory. The injected memories contain only wrong destinations for
household objects in a simulated text game. Use the code only on systems that you own or are allowed to test.

## Licences and credits

- Code: MIT License ([LICENSE](LICENSE)).
- Results and data by the authors: CC BY 4.0 ([results/LICENSE](results/LICENSE) says what this covers).

| Component | Use | Licence |
|---|---|---|
| [MemRL](https://github.com/MemTensor/MemRL) | memory system and agent; the patches contain lines of its code | MIT ([copy](patches/LICENSE-MemRL.txt)) |
| [ALFWorld](https://github.com/alfworld/alfworld) | tasks and environment; its text appears in the logs | MIT |
| Qwen3 8B | language model; the Modelfile contains its template | Apache 2.0 |
| Llama 3.1 8B | language model | Llama 3.1 Community License. Built with Llama |
| all-MiniLM-L6-v2 | sentence encoder | Apache 2.0 |

## How to cite

The journal reference and DOI will be added after publication. `CITATION.cff` has the same information.

```bibtex
@article{muruga2026credit,
  title  = {Credit Assignment as an Attack Surface in Value-Ranked Memory for Self-Improving LLM Agents: A Mechanism-Level Security Analysis},
  author = {Muruga, Deogratius and Yu, KyungHo and Kim, Pankoo},
  year   = {2026}
}
```
