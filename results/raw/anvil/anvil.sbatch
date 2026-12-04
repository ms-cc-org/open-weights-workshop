#!/bin/bash
#SBATCH -A cis260907-gpu
#SBATCH -p gpu
#SBATCH -N 1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=00:30:00
#SBATCH -J openweights
#SBATCH --output=anvil-%j.out
set -euo pipefail

# ---- Edit these for your site; see docs/systems.md ----
PYTHON_MODULE=python/3.9.5                 # find with: module spider python
WORKSHOP_ENV="/home/x-pnara/open-weights-workshop/ow-env"         # venv created in docs/systems.md
export HF_HOME="/anvil/projects/x-cis260907/hf-cache"     # staged model location
# --------------------------------------------------------
if [[ "$PYTHON_MODULE$WORKSHOP_ENV$HF_HOME" == *"<"* ]]; then
  echo "Edit the placeholder paths at the top of slurm/delta.sbatch first." >&2
  exit 1
fi

module purge
module load python/3.9.5
source "$WORKSHOP_ENV/bin/activate"
export HF_HUB_OFFLINE=1   # the model must already be staged; never download inside the job

hostname
nvidia-smi
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())'
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 64 \
  --output "results/anvil-${SLURM_JOB_ID}-64.jsonl"
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 \
  --output "results/anvil-${SLURM_JOB_ID}-128.jsonl"
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 --dtype bfloat16 \
  --output "results/anvil-${SLURM_JOB_ID}-128-bf16.jsonl"
python scripts/summarize.py "results/anvil-${SLURM_JOB_ID}-64.jsonl" "results/anvil-${SLURM_JOB_ID}-128.jsonl" \
  "results/anvil-${SLURM_JOB_ID}-128-bf16.jsonl"
