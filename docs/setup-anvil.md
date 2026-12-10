# Step by step: Purdue Anvil

This is the sequence that was run on Anvil on 2026-12-03, written so you can follow it without prior HPC or Python experience. Copy each command one at a time. Lines starting with `#` are comments; you don't type them. Read [Delta's guide](setup-delta.md) for more explanation of each step; the ideas are the same.

Replace every value in `<ANGLE_BRACKETS>` with your own, and remove the brackets:

| Placeholder | What it is | How to find it |
|---|---|---|
| `<ACCESS_USERNAME>` | Your ACCESS ID. On Anvil your login is `x-<ACCESS_USERNAME>` | ACCESS profile; `whoami` after you log in |
| `<ALLOCATION>` | Your allocation code, e.g. `abc123456` | `mybalance` (step 1) |
| `<GPU_ACCOUNT>` | The GPU account to charge, usually `<ALLOCATION>-gpu` | `mybalance` (step 1) |
| `<PYTHON_MODULE>` | The site Python module. Validated: `python/3.9.5` | `module spider python` (step 2) |

Use the account ending in `-gpu`. An account ending in `-ai` is for Anvil's separate AI (H100) partition, and a CPU account rejects GPU jobs.

**Where am I?** The **login node** (where `ssh` puts you) has no GPU but has internet. A **compute node** (names like `g014`) has a GPU. Your prompt shows which.

## 1. Log in and find your storage (login node)

Anvil uses SSH keys rather than passwords; follow "Logging in" in the [Anvil user guide](https://www.rcac.purdue.edu/knowledge/anvil) first if you have not set one up.

```bash
ssh x-<ACCESS_USERNAME>@anvil.rcac.purdue.edu
mybalance                               # lists <GPU_ACCOUNT> and SUs left; note the balance
myquota                                 # shows your project folder, e.g. /anvil/projects/x-<ALLOCATION>
```

Keep the model and environment in project storage, not your home directory:

```bash
export PS=/anvil/projects/x-<ALLOCATION>/$USER/open-weights
mkdir -p "$PS"
cd "$PS"
git clone -b technical-validation https://github.com/ms-cc-org/open-weights-workshop.git   # development branch, until merged into main
cd open-weights-workshop
tmux new -s ow                          # protects long steps from disconnects; see setup-delta.md step 2
```

## 2. Build the Python environment (login node)

```bash
module purge
module spider python                    # lists Python versions
module load <PYTHON_MODULE>             # validated: python/3.9.5
which python; python --version
python -m venv "$PS/ow-env"
source "$PS/ow-env/bin/activate"
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import torch, transformers; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), transformers.__version__)'
```

**You should see** a list containing `sm_80`, for example `2.8.0+cu128 12.8 [..., 'sm_80', ...] 4.57.6`.

`module purge` may print that `xalt` was not unloaded. That's expected and harmless. Site GPU modules such as CUDA appear only after `module load modtree/gpu`; the pip-installed PyTorch includes its own CUDA and does not need them.

## 3. Download the model once (login node, about 3 GB)

Skip this if a facilitator has given you a shared `HF_HOME` path.

```bash
export HF_HOME="$PS/hf-cache"
mkdir -p "$HF_HOME"
hf download Qwen/Qwen2.5-1.5B-Instruct
du -sh "$HF_HOME"                       # about 2.9G
HF_HUB_OFFLINE=1 python -c "from transformers import AutoTokenizer; print(AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct').__class__)"
```

**You should see** a tokenizer class name. Facilitators sharing the folder: `chmod -R g+rX "$PS"`.

## 4. Run on a GPU interactively (compute node)

`gpu-debug` is for short tests (30-minute limit) and usually starts sooner than `gpu`.

```bash
sinteractive -p gpu-debug -A <GPU_ACCOUNT> -N 1 -n 4 --gpus-per-node=1 -t 00:30:00
```

On the compute node:

```bash
hostname; nvidia-smi
export PS=/anvil/projects/x-<ALLOCATION>/$USER/open-weights
cd "$PS/open-weights-workshop"
module purge; module load <PYTHON_MODULE>
source "$PS/ow-env/bin/activate"
export HF_HOME="$PS/hf-cache" HF_HUB_OFFLINE=1   # or the shared HF_HOME your facilitator gave you
python -c 'import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

**You should see** `True NVIDIA A100-SXM4-40GB`. Then run the commands in [Delta step 5](setup-delta.md#5-run-on-a-gpu-interactively-compute-node), from `run_inference.py` through `exit`. On 2026-12-03 Anvil gave about 43–44 tokens/s.

## 5. Run as a batch job (login node)

Edit the three lines between the `Edit these` markers in `slurm/anvil.sbatch` (`nano slurm/anvil.sbatch`):

```bash
PYTHON_MODULE="<PYTHON_MODULE>"
WORKSHOP_ENV="/anvil/projects/x-<ALLOCATION>/x-<ACCESS_USERNAME>/open-weights/ow-env"
export HF_HOME="/anvil/projects/x-<ALLOCATION>/x-<ACCESS_USERNAME>/open-weights/hf-cache"
```

Don't add any command above the `#SBATCH` lines: Slurm stops reading them at the first command, and the job is then rejected (see `QOSMinGRES` in [troubleshooting](troubleshooting.md)).

```bash
head -12 slurm/anvil.sbatch             # the #SBATCH lines must come first
mybalance                               # balance before
sbatch -A <GPU_ACCOUNT> slurm/anvil.sbatch
squeue -u $USER                         # repeat until the job is gone
tail -20 anvil-<JOBID>.out              # summary table
sacct -u $USER -S today -X --format=JobID,Partition%22,Submit,Start,Elapsed,State,AllocTRES%45
mybalance                               # balance after
```

The `gpu` batch queue waited about 5 hours in testing; the job itself took under 2 minutes.
