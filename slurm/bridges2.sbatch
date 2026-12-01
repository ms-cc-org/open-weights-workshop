#!/bin/bash
#SBATCH --job-name=openweights
#SBATCH --partition=GPU-shared
#SBATCH --gres=gpu:v100-32:1
#SBATCH --time=01:00:00
#SBATCH --output=bridges-%j.out
set -euo pipefail
# Submit from the repository root; specify account via sbatch -A ACCOUNT if required.
# Activate your validated site-specific environment before running Python.
nvidia-smi
python scripts/benchmark.py --prompts data/prompts.jsonl --output "results/bridges-${SLURM_JOB_ID}.jsonl"
