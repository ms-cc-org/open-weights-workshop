# GPU access and environment

These examples require validation against your allocation, current site documentation, policies and available software. For tested, numbered steps see [Delta](setup-delta.md) and [Anvil](setup-anvil.md). Replace every value in `<ANGLE_BRACKETS>` with your own. Do not run inference on login nodes. Use your own authorized account; do not share credentials or tokens.

## Bridges-2

An active Bridges-2 GPU allocation and PSC account are required. `projects` lists your allocations and remaining balance. Once connected, request a single shared GPU for a short test (replace the GPU type and account as appropriate; `-A` is needed if you belong to more than one allocation):

```bash
interact -p GPU-shared --gres=gpu:v100-32:1 -t 01:00:00 -A <ACCOUNT>
```

This waits in a queue. When the prompt changes to a compute node, run `nvidia-smi`. Check the site guide for account flags and other GPU types. Exit the interactive shell promptly to release resources. For batch use, see `slurm/bridges2.sbatch`.

## NCSA Delta

An active Delta GPU allocation and NCSA account are required. `accounts` lists available project accounts. Replace `<ACCOUNT>` with your project account:

```bash
srun --account=<ACCOUNT> --partition=gpuA100x4-interactive --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --gpus-per-node=1 --mem=16g --time=01:00:00 --pty /bin/bash
```

This queues until resources are available. Check `nvidia-smi` on the compute node. `gpuA100x4-interactive` usually starts sooner but has a shorter time limit and different charging policies than `gpuA100x4`; the facilitator will say which to use. DeltaAI is a different system and this command is not a DeltaAI recipe. See `slurm/delta.sbatch` for a batch example.

## Purdue Anvil

An active Anvil GPU allocation is required. Your Anvil username is your ACCESS ID with an `x-` prefix (`ssh x-<ACCESS_USERNAME>@anvil.rcac.purdue.edu`). `mybalance` lists your allocations. Replace `<GPU_ACCOUNT>` with that GPU allocation name (the one ending in `-gpu`):

```bash
sinteractive -p gpu-debug -A <GPU_ACCOUNT> -N 1 -n 4 --gpus-per-node=1 -t 00:30:00
```

This queues until resources are available. Check `nvidia-smi` on the compute node. `gpu-debug` is for short tests (30-minute limit, at most 2 GPUs per job) and usually starts sooner. For longer sessions use `-p gpu` with a longer `-t` (maximum 48 hours); expect longer waits. GPU nodes have 4 A100s each. Jobs are charged per GPU-hour, so exit as soon as you finish. Site GPU modules such as CUDA appear only after `module load modtree/gpu`; the pip-installed PyTorch in the workshop venv bundles its own CUDA and does not need them. See `slurm/anvil.sbatch` for a batch example.

## Software and model setup

The validated Python modules are `python/3.13.5-gcc13.3.1` on Delta and `python/3.9.5` on Anvil; on other sites, ask the facilitator or check `module spider python`. Install the pinned packages in `requirements.txt` into an isolated environment in project storage (home directories are small). Example (only when the site permits pip installation and outbound access):

```bash
module load <PYTHON_MODULE>          # find with: module spider python
python -m venv <PROJECT_STORAGE>/ow-env     # this folder is WORKSHOP_ENV in the .sbatch files
source <PROJECT_STORAGE>/ow-env/bin/activate
python -m pip install -r requirements.txt
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_arch_list())'
```

A Python environment alone does not guarantee a compatible GPU driver or CUDA build. On a GPU node, `torch.cuda.is_available()` must print `True` and the architecture list must include the GPU: `sm_70` for V100 (Bridges-2), `sm_80` for A100 (Delta, Anvil). The torch build pinned in `requirements.txt` (2.8.0+cu128) lists both `sm_70` and `sm_80`; it has been validated on Anvil but not yet on Bridges-2. If `sm_70` is missing, install a PyTorch build for an older CUDA from the PyTorch index or use the site's PyTorch module.

### Staging the model

The model (`Qwen/Qwen2.5-1.5B-Instruct`, about 3 GB) is downloaded once by the facilitator, before the workshop, into shared project storage, from a login or data-transfer node where outbound access is permitted:

```bash
export HF_HOME=<PROJECT_STORAGE>/hf-cache
hf download Qwen/Qwen2.5-1.5B-Instruct     # older huggingface_hub: huggingface-cli download ...
chmod -R g+rX "$HF_HOME"                   # let project members read it
```

Participants then point at the staged copy inside their GPU job and work offline:

```bash
export HF_HOME=<PROJECT_STORAGE>/hf-cache
export HF_HUB_OFFLINE=1
python scripts/run_inference.py --prompt 'Say hi.'
```

Package installation and model download may be blocked on compute nodes, and dozens of simultaneous downloads should be avoided, so coordinate the cache location with the site. `HF_HUB_OFFLINE=1` makes a missing model fail immediately instead of trying the network. Model weights should not be committed to Git.
