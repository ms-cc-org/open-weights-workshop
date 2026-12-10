#!/bin/bash
#SBATCH --job-name=openweights
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --time=00:30:00
#SBATCH --output=bridges-%j.out
set -euo pipefail
# Submit from the repository root: sbatch slurm/bridges2.sbatch
# Add -A <ACCOUNT> if you belong to more than one allocation (list them with: projects).

# ---- Edit these for your site; see docs/systems.md ----
PYTHON_MODULE="<PYTHON_MODULE>"                 # find with: module spider python
WORKSHOP_ENV="<PROJECT_STORAGE>/ow-env"         # venv created in docs/systems.md
export HF_HOME="<PROJECT_STORAGE>/hf-cache"     # staged model location
# --------------------------------------------------------
if [[ "$PYTHON_MODULE$WORKSHOP_ENV$HF_HOME" == *"<"* ]]; then
  echo "Edit the placeholder paths at the top of slurm/bridges2.sbatch first." >&2
  exit 1
fi

module purge
module load "$PYTHON_MODULE"
source "$WORKSHOP_ENV/bin/activate"
export HF_HUB_OFFLINE=1   # the model must already be staged; never download inside the job

hostname
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())'
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 64 \
  --output "results/bridges-${SLURM_JOB_ID}-64.jsonl"
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 \
  --output "results/bridges-${SLURM_JOB_ID}-128.jsonl"
python scripts/summarize.py "results/bridges-${SLURM_JOB_ID}-64.jsonl" "results/bridges-${SLURM_JOB_ID}-128.jsonl"
