# settings.sh - local settings shared by every launcher (sourced, not run).
# Override any value in the environment, e.g. OLLAMA_URL=http://192.0.2.1:11434 bash launchers/run_experiment3.sh
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export OLLAMA_URL="${OLLAMA_URL:-http://localhost:11434}"                      # Ollama server (availability check)
export CONDA_ENV_DIR="${CONDA_ENV_DIR:-$HOME/miniconda3/envs/memoryrl}"        # conda environment with the dependencies
export MINILM_PATH="${MINILM_PATH:-$HOME/models/all-MiniLM-L6-v2}"             # local copy of the sentence encoder
export MEMRL_CONFIG="${MEMRL_CONFIG:-$REPO/configs/rl_alf_config.local.yaml}"  # base MemRL configuration (sets the LLM address)
