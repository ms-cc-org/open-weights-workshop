#!/bin/bash
#SBATCH --job-name=openweights
#SBATCH --partition=gpuA100x4
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1
#SBATCH --mem=16g
#SBATCH --time=01:00:00
#SBATCH --output=delta-%j.out
set -euo pipefail
# Submit from repository root: sbatch -A YOUR_ACCOUNT slurm/delta.sbatch
# Activate your validated site-specific environment before running Python.
nvidia-smi
python scripts/benchmark.py --prompts data/prompts.jsonl --output "results/delta-${SLURM_JOB_ID}.jsonl"
