#!/bin/bash
#SBATCH --job-name=openweights
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-node=1
#SBATCH --mem=16g
#SBATCH --time=00:30:00
#SBATCH --output=delta-%j.out
set -euo pipefail
# Submit from repository root: sbatch --account=<ACCOUNT> slurm/delta.sbatch
# Delta requires an account; list yours with: accounts

# ---- Edit these for your site; see docs/setup-delta.md step 6 ----
PYTHON_MODULE="<PYTHON_MODULE>"                # validated: python/3.13.5-gcc13.3.1; find with: module spider python
WORKSHOP_ENV="/projects/<PROJECT>/<NCSA_USERNAME>/open-weights/ow-env"        # venv from docs/setup-delta.md step 3
export HF_HOME="/projects/<PROJECT>/<NCSA_USERNAME>/open-weights/hf-cache"    # staged model location
# --------------------------------------------------------
if [[ "$PYTHON_MODULE$WORKSHOP_ENV$HF_HOME" == *"<"* ]]; then
  echo "Edit the placeholder paths at the top of slurm/delta.sbatch first." >&2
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
  --output "results/delta-${SLURM_JOB_ID}-64.jsonl"
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 \
  --output "results/delta-${SLURM_JOB_ID}-128.jsonl"
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 --dtype bfloat16 \
  --output "results/delta-${SLURM_JOB_ID}-128-bf16.jsonl"
python scripts/summarize.py "results/delta-${SLURM_JOB_ID}-64.jsonl" "results/delta-${SLURM_JOB_ID}-128.jsonl" \
  "results/delta-${SLURM_JOB_ID}-128-bf16.jsonl"
