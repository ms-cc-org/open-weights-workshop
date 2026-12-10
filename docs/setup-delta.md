# Step by step: NCSA Delta

This is the full sequence that was run on Delta on 2026-12-03, written so you can follow it without prior HPC or Python experience. Copy each command one at a time. Lines starting with `#` are comments; you don't type them.

Replace every value in `<ANGLE_BRACKETS>` with your own, and remove the brackets:

| Placeholder | What it is | How to find it |
|---|---|---|
| `<NCSA_USERNAME>` | Your NCSA login name | Your NCSA account email; `whoami` after you log in |
| `<ACCOUNT>` | The GPU allocation that pays for the job, e.g. `abcd-delta-gpu` | `accounts` (step 1) |
| `<PROJECT>` | The four-letter project code at the start of `<ACCOUNT>`, e.g. `abcd` | Same as above |
| `<LOGIN_NODE>` | The login node you landed on, e.g. `dt-login04` | `hostname` (step 1) |
| `<PYTHON_MODULE>` | The site Python module. Validated: `python/3.13.5-gcc13.3.1` | `module spider python` (step 3) |

**Where am I?** Every step says whether it runs on the **login node** (where `ssh` puts you; no GPU, has internet) or a **compute node** (has a GPU, usually no internet). Your prompt shows which: compute nodes have names like `gpua012`.

## 1. Log in and find your storage (login node)

```bash
ssh <NCSA_USERNAME>@login.delta.ncsa.illinois.edu    # needs your NCSA password and Duo
hostname                                             # note this: it is <LOGIN_NODE>
accounts                                             # lists <ACCOUNT> and hours left; note the balance
quota                                                # home, projects and work usage
```

If your prompt starts with `(base)`, conda is active and will hide the workshop Python. Run `conda deactivate`.

Keep the model and environment out of your home directory, which is small. Check which project folder exists and is writable:

```bash
ls -ld /projects/<PROJECT> /work/hdd/<PROJECT> 2>/dev/null
```

Use the one that exists (the steps below use `/projects`). `PS` is a shortcut name for your workshop folder; you'll set it again in every new terminal:

```bash
export PS=/projects/<PROJECT>/$USER/open-weights
mkdir -p "$PS"
cd "$PS"
git clone -b technical-validation https://github.com/ms-cc-org/open-weights-workshop.git   # development branch, until merged into main
cd open-weights-workshop
```

## 2. Protect long steps from disconnects (login node)

Installs, downloads and interactive GPU sessions stop if your connection drops. Run them inside `tmux`:

```bash
tmux new -s ow          # start a session called "ow"
```

If you are disconnected, log back in **to the same login node** and reattach:

```bash
ssh <NCSA_USERNAME>@<LOGIN_NODE>.delta.ncsa.illinois.edu
tmux attach -t ow
```

To scroll in tmux, press `Ctrl-b` then `[`, use the arrow keys, and press `q` to stop.

## 3. Build the Python environment (login node, about 5–10 minutes)

A *module* is a site-provided piece of software; a *venv* (virtual environment) is your own folder of Python packages on top of it.

```bash
module purge
module spider python                    # lists Python versions
module load <PYTHON_MODULE>             # validated: python/3.13.5-gcc13.3.1
which python; python --version          # must be the module's python, not one under conda
python -m venv "$PS/ow-env"
source "$PS/ow-env/bin/activate"        # your prompt now starts with (ow-env)
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -c 'import torch, transformers; print(torch.__version__, torch.version.cuda, torch.cuda.get_arch_list(), transformers.__version__)'
```

**You should see** a list that contains `sm_80` (the A100 architecture), for example `2.8.0+cu128 12.8 [..., 'sm_80', ...] 4.57.6`. If `sm_80` is missing, stop and see [troubleshooting](troubleshooting.md).

The site module `pytorch-conda` is a fallback only if the pip-installed torch does not work on the A100s.

## 4. Download the model once (login node, about 3 GB)

Skip this step if a facilitator has given you a shared `HF_HOME` path; use theirs instead.

```bash
export HF_HOME="$PS/hf-cache"           # where the model is stored
hf download Qwen/Qwen2.5-1.5B-Instruct
du -sh "$HF_HOME"                       # should be about 2.9G
ls "$HF_HOME/hub/models--Qwen--Qwen2.5-1.5B-Instruct/snapshots/"
```

Check that it loads with the network switched off:

```bash
HF_HUB_OFFLINE=1 python -c "from transformers import AutoTokenizer; print(AutoTokenizer.from_pretrained('Qwen/Qwen2.5-1.5B-Instruct').__class__)"
```

**You should see** a class name such as `Qwen2TokenizerFast`. If the download was interrupted, run `hf download` again; it resumes.

Facilitators sharing this folder with participants: run `chmod -R g+rX "$PS"`. Files in `/projects/<PROJECT>` already get the project's group automatically.

## 5. Run on a GPU interactively (compute node)

Stay inside tmux. Note the time, so you can see how long you wait in the queue.

```bash
srun --account=<ACCOUNT> --partition=gpuA100x4-interactive --nodes=1 --ntasks=1 \
  --cpus-per-task=4 --gpus-per-node=1 --mem=16g --time=00:30:00 --pty /bin/bash
```

When the prompt shows a compute node name, set up the session again (a new shell starts clean):

```bash
hostname; nvidia-smi                    # GPU name, and "CUDA Version" must be >= 12.8 for this torch
export PS=/projects/<PROJECT>/$USER/open-weights
cd "$PS/open-weights-workshop"
module purge; module load <PYTHON_MODULE>
source "$PS/ow-env/bin/activate"
export HF_HOME="$PS/hf-cache" HF_HUB_OFFLINE=1   # or the shared HF_HOME your facilitator gave you
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name(0))'
```

**You should see** `True` and `NVIDIA A100-SXM4-40GB`. If it doesn't print `True`, stop and type `exit`.

Then run the exercises from the [participant guide](participant-guide.md):

```bash
python scripts/run_inference.py --prompt 'Explain reproducibility in research in two sentences.'
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 64  --output results/run-64.jsonl
python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 --output results/run-128.jsonl
python scripts/benchmark.py --prompts data/prompts.jsonl --dtype bfloat16 --output results/run-bf16.jsonl
python scripts/benchmark.py --prompts data/prompts.jsonl --do-sample --output results/run-sample.jsonl
python scripts/summarize.py results/run-*.jsonl --rubric results/eval.csv
exit                                    # release the GPU straight away; you are charged until you do
```

Each benchmark prints lines like `reproducibility [1/3]: 42.51 tokens/s` and ends with `Saved 9 records`. On 2026-12-03 these runs took about 40–44 tokens/s.

## 6. Run the same thing as a batch job (login node)

A batch job runs unattended and keeps going if you disconnect. Its output goes to a log file.

Open `slurm/delta.sbatch` in an editor (`nano slurm/delta.sbatch`; save with `Ctrl-o`, Enter, exit with `Ctrl-x`) and set the three lines between the `Edit these` markers:

```bash
PYTHON_MODULE="<PYTHON_MODULE>"
WORKSHOP_ENV="/projects/<PROJECT>/<NCSA_USERNAME>/open-weights/ow-env"
export HF_HOME="/projects/<PROJECT>/<NCSA_USERNAME>/open-weights/hf-cache"
```

Then, from the repository folder:

```bash
cd /projects/<PROJECT>/$USER/open-weights/open-weights-workshop
accounts                                # balance before
sbatch --account=<ACCOUNT> slurm/delta.sbatch    # prints "Submitted batch job <JOBID>"
squeue -u $USER                         # PD = waiting, R = running; repeat until the job is gone
```

The `gpuA100x4` batch queue waited about 16 hours in testing. When the job no longer appears in `squeue`:

```bash
less delta-<JOBID>.out                  # q to quit; nvidia-smi output is near the top
tail -20 delta-<JOBID>.out              # the summary table
sacct -u $USER -S today -X --format=JobID,Partition%22,Submit,Start,Elapsed,State,AllocTRES%45
accounts                                # balance after
```

Queue wait is `Start` minus `Submit`. Record these numbers for your [resource estimate](participant-guide.md).

## 7. Coming back later

In any new terminal, before running anything:

```bash
conda deactivate 2>/dev/null            # only if the prompt shows (base)
export PS=/projects/<PROJECT>/$USER/open-weights
cd "$PS/open-weights-workshop"
module load <PYTHON_MODULE>
source "$PS/ow-env/bin/activate"
export HF_HOME="$PS/hf-cache"
ls "$PS"                                # ow-env and hf-cache should both be there
```

If `ow-env` is missing or `import torch` fails, the install stopped partway: rerun `python -m pip install -r requirements.txt` (pip skips what is already installed). If `hf-cache` is missing or much smaller than 2.9 GB, rerun `hf download Qwen/Qwen2.5-1.5B-Instruct`.
