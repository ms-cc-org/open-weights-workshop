#!/bin/bash
#SBATCH --job-name=openweights
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=anvil-%j.out
set -euo pipefail
# Resources match validated job 22542420 (2026-12-03, A100-40GB, 1m34s wall).
# Submit from repository root: sbatch -A <GPU_ACCOUNT> slurm/anvil.sbatch

# ---- Edit these for your site; see docs/setup-anvil.md step 5 ----
PYTHON_MODULE="<PYTHON_MODULE>"                # validated: python/3.9.5; find with: module spider python
WORKSHOP_ENV="/anvil/projects/x-<ALLOCATION>/x-<ACCESS_USERNAME>/open-weights/ow-env"      # venv built on Anvil (not a copy of Delta's)
export HF_HOME="/anvil/projects/x-<ALLOCATION>/x-<ACCESS_USERNAME>/open-weights/hf-cache"  # staged model location
# --------------------------------------------------------
if [[ "$PYTHON_MODULE$WORKSHOP_ENV$HF_HOME" == *"<"* ]]; then
  echo "Edit the placeholder paths at the top of slurm/anvil.sbatch first." >&2
  exit 1
fi

module purge
module load "$PYTHON_MODULE"
source "$WORKSHOP_ENV/bin/activate"
export HF_HUB_OFFLINE=1   # the model must already be staged; never download inside the job
export TRITON_DEFAULT_FP_FUSION=1   # keep current Triton behavior and silence its deprecation warning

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
