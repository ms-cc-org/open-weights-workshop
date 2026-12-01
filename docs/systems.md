# GPU access and environment

These examples require validation against your allocation, current site documentation, policies and available software. Do not run inference on login nodes. Use your own authorized account; do not share credentials or tokens.

## Bridges-2

An active Bridges-2 GPU allocation and PSC account are required. Once connected, request a single shared GPU for a short test (replace the GPU type and account as appropriate):

```bash
interact -p GPU-shared --gres=gpu:v100-32:1 -t 01:00:00
```

This waits in a queue. When the prompt changes to a compute node, run `nvidia-smi`. Check the site guide for account flags and other GPU types. Exit the interactive shell promptly to release resources. For batch use, see `slurm/bridges2.sbatch`.

## NCSA Delta

An active Delta GPU allocation and NCSA account are required. `accounts` lists available project accounts. Replace `ACCOUNT` with your project account:

```bash
srun -A ACCOUNT --partition=gpuA100x4 --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --gpus=1 --mem=16g --time=01:00:00 --pty /bin/bash
```

This queues until resources are available. Check `nvidia-smi` on the compute node. `gpuA100x4-interactive` has different time and charging policies. DeltaAI is a different system and this command is not a DeltaAI recipe. See `slurm/delta.sbatch` for a batch example.

## Software and model setup

Obtain site-specific Python/PyTorch module or container instructions from the facilitator. Once you have a working NVIDIA-compatible PyTorch environment, install compatible versions of the packages in `requirements.txt` into an isolated environment. Example (only when the site permits pip installation and outbound access):

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.cuda.is_available())'
```

A Python environment alone does not guarantee a compatible GPU driver or CUDA build. Package installation and model download may be blocked on compute nodes. If so, follow site guidance to stage the environment and model in accessible storage before the job; set `HF_HOME` to an approved filesystem with sufficient space. Verify the staged model with `HF_HUB_OFFLINE=1`. Avoid dozens of simultaneous downloads by coordinating an approved cache strategy with the site. Model weights should not be committed to Git.
