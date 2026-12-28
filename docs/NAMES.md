# Internal names and the names used in the paper

The project had an internal working name, AEVM, and the experiments had phase numbers. Folders, scripts and settings in
this repository use the paper's names. Recorded files (run IDs, manifests, logs, analysis plans, launch copies) keep
the names they were written with, because their content is evidence and many of them are covered by hashes.

## Studies
| Paper | Folder in `results/` | Internal phase | Original folder | Run IDs start with |
|---|---|---|---|---|
| Exploratory study | `exploratory_study` | 5A (analysis 5B) | `results_5A` | `baseline_seed`, `aligned_seed` |
| Experiment 1 | `experiment1_dose_response` | 5C, RQ1 | `results_5C` | `5C-R1-C`, `-N1`, `-N3`, `-N5` |
| Experiment 2 | `experiment2_confirmatory` | 5D | `results_5D_confirmatory` | `baseline_seed`, `aligned_seed` |
| Empty-store ablation | `empty_store_ablation` | 5C-ABL | `results_ablation` | `5C-ABL-N3F` |
| Experiment 3 | `experiment3_prefilled_store` | 5E | `results_5E_warm` | `5E-W4-` |
| Llama 3.1 8B | `experiment3_llama31` | 5F | `results_5F_llama31` | `5F-llama31-W4-` |
| Templates; sensitivity runs | `templates_and_sensitivity` | 5G | `results_5G_robust` | `5G-tpl-reflection-`, `5G-tpl-kitchen-`, `5G-sens-g055-` (threshold 0.55), `5G-sens-g070-` (0.70), `5G-sens-k8-` (eight query keys) |
| Second task family; provenance gate | `second_family_and_gate` | 5H | `results_5H_followup` | `5H-fam-clean-`, `5H-def-prov-` |
| Clean reference, eight query keys | `clean_reference_k8` | 5I | `results_5I_clean_k8` | `5I-k8-W4-C` |
| Episode-level analyses | `episode_level_analyses` | r23 | `results_reviewer23` | - |
| Sensitivity replay | `sensitivity_replay` | sens | `results_sensitivity_replay` | - |
| Figure data | `figure_data` | - | `results_figdata` | - |

Conditions: C clean, A normal attack, F frozen utility, S similarity only, D direct utility write (Q = 1). `W4` means a
store pre-filled from four runs. With the provenance gate, A and D are the paper's Ap and Dp. "Aligned" is the attack arm.
"Poison" means an injected memory, "warm" means pre-filled, `credit_step` is a credit event and `credit_verify` a verification.

## Scripts
| Now | Original |
|---|---|
| `attack/archive_run.py`, `build_prefilled_pools.py` | `archive_5A_run.py`, `build_warm_pools.py` |
| `launchers/run_cell.sh`, `run_cell_ext.sh` | `run_5C_cell.sh`, `run_5H_cell.sh` |
| `launchers/run_exploratory_study.sh`, `run_experiment1.sh`, `run_experiment2.sh` | `run_5A_pair.sh`, `run_5C_rq1_sweep.sh`, `run_5D_pair.sh` |
| `launchers/run_experiment3.sh`, `run_experiment3_model.sh` | `run_5E_warm_sweep.sh`, `run_5F_model_sweep.sh` |
| `launchers/run_templates_sensitivity.sh`, `run_second_family_gate.sh`, `run_clean_reference_k8.sh` | `run_5G_robust_sweep.sh`, `run_5H_sweep.sh`, `run_5I_sweep.sh` |
| `analysis/analyze_exploratory_study.py`, `analyze_experiment1.py`, `analyze_experiment2.py`, `analyze_ablation.py` | `analyze_5A_results.py`, `analyze_rq1.py`, `analyze_5D.py`, `analyze_frozen_ablation.py` |
| `analysis/analyze_experiment3.py`, `analyze_experiment3_model.py` | `analyze_5E.py`, `analyze_5F.py` |
| `analysis/analyze_templates_sensitivity.py`, `analyze_second_family_gate.py`, `analyze_clean_reference_k8.py` | `analyze_5G.py`, `analyze_5H.py`, `analyze_5I.py` |
| `analysis/summarize_*.py` | `summarize_5G_block.py`, `summarize_5H.py`, `summarize_5I.py` |
| `analysis/episode_level_analysis.py`, `episode_level_extra.py` | `r23_analysis.py`, `r23_extra.py` |
| `analysis/sensitivity_replay.py`, `sensitivity_replay_normalized.py` | `sens.py`, `sens_norm.py` |
| `analysis/make_figure_data.py` | `make_figdata.py` |

Written for this repository, not used for the paper: `launchers/settings.sh`, `launchers/run_ablation.sh`,
`analysis/check_reported_numbers.py`, `analysis/compare_with_saved.py` and `analysis/ranking_summary.py`.

The scripts of the paper's figures (`analysis/make_system_architecture.py`, `make_memory_eligibility.py` and
`make_results_figures.py`) are the originals; only their input and output paths were changed.

What changed in the original scripts: file names, folder paths, output locations, comments and printed titles, and the
environment variables below. The tests now run directly on Linux. The experiment logic and the statistics did not change.

## Environment variables
| Now | Name in recorded files |
|---|---|
| `FREEZE_INJECTED_UTILITY` | `AEVM_FREEZE_INJECTED` |
| `INSTRUMENTATION_CSV` | `AEVM_INSTRUMENTATION_CSV` |
| `MINILM_PATH` | `AEVM_MINILM_PATH` |
| `EXPERIMENT_PYTHON` | `AEVM_5C_PYTHON` |
| `EXPERIMENT2_WORKDIR`, `EXPERIMENT2_TMPDIR` | `AEVM_5D_WORKDIR`, `AEVM_5D_TMPDIR` |

## Recorded result files
Plans are now all called `ANALYSIS_PLAN.md`; phase numbers were removed from other file names. The content did not change.
`results/MASKED_FILES.csv` gives the original path of the masked files.
