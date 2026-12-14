# Prerequisites

One needs before the workshop: the skills to follow along, the accounts and access to log in to a GPU system, and the right setup on your own computer. The workshop runs on **NCSA Delta** and **Purdue Anvil** (both tested). Bridges-2 is not yet tested.

Account setup can take several days, so start the [platform prerequisites](#2-platform-prerequisites) as soon as you register.

## Quick checklist

**Knowledge**
- [ ] Open a terminal and run commands, move between folders and edit a text file.
- [ ] Difference between a login node and a compute node, and that GPU work runs in a Slurm job.
- [ ] Python script with command-line options and a virtual environment is.

**Platform**
- [ ] ACCESS account and **ACCESS username** (ACCESS ID).

## 1. Knowledge prerequisites

### Command line (Linux shell)
- Open a terminal and connect to a remote machine with `ssh`.
- Navigate and inspect files: `pwd`, `ls`, `cd`, `mkdir`, `cat`, `less`, `tail`.
- Edit a file in a terminal editor such as `nano` (save with `Ctrl-o`, exit with `Ctrl-x`).
- Understand paths (`/projects/abcd/...`), environment variables (`export HF_HOME=...`, `echo $HF_HOME`) and `$USER`.
- Recognize placeholders such as `<ACCOUNT>` in instructions and replace them, brackets included, with your own values.

### HPC basics

- **Login node vs compute node.** `ssh` lands you on a shared login node: no GPU, has internet, used for setup only. GPU work runs on a compute node you request from the scheduler. Compute nodes usually have no internet, which is why the model is downloaded in advance.
- **Slurm, the job scheduler.** Know that you request resources (partition, account, GPUs, time) and may wait in a queue. Recognize:
  - interactive sessions: `srun --pty` (Delta) and `sinteractive` (Anvil);
  - batch jobs: `sbatch`, then `squeue -u $USER` to check and `sacct` to see what ran;
  - job states: `PD` (pending) and `R` (running).
- **Allocations and charging.** Jobs are charged to an allocation account in service units (SUs) or GPU-hours while they run, so you release the GPU (`exit`) as soon as you finish.
- **Storage.** Home directories are small; environments and models go in project storage. Check usage with `quota` (Delta) or `myquota` (Anvil).
- **Software modules.** Sites provide software through `module spider`, `module load` and `module purge`.

### Python

- Run a script with options from the command line, e.g. `python scripts/benchmark.py --max-new-tokens 64 --output results/run-64.jsonl`.
- Know what a virtual environment (`venv`) is, how to activate it (`source .../bin/activate`) and how `pip install -r requirements.txt` installs packages into it.
- Read a Python error message well enough to find the last line and search for it in [troubleshooting](troubleshooting.md).

## 2. Platform prerequisites

### ACCESS account and username

[ACCESS](https://access-ci.org/) is the NSF program that provides the national research computing systems used here, including Delta and Anvil.
- **Create an ACCESS account** at [access-ci.org](https://access-ci.org/) ("Register" / create an ACCESS ID).
- **Your ACCESS username (ACCESS ID)** is the identifier shown in your ACCESS profile. It is what the facilitator needs to add you to an allocation, and on Anvil it becomes your login name (`x-<ACCESS_USERNAME>`).

### Verify access before the workshop

At least a few days before, log in to each system you will use and run:

```bash
hostname                     # you are on a login node
accounts                     # Delta;  on Anvil: mybalance
quota                        # Delta;  on Anvil: myquota
module spider python         # Python modules are available
git --version                # git is available
```

If login fails, or no GPU account is listed, contact the facilitator straight away. Account problems usually can't be fixed on the day.

## 3. Other prerequisites

- **Data.** Use only public or synthetic prompts. Do not enter sensitive, restricted, personal or proprietary data, even though the model runs locally. Site policies and data agreements still apply.
- **Model license.** The default model, [`Qwen/Qwen2.5-1.5B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct), is Apache-2.0. Skim the model card. No Hugging Face account or token is needed for this model.
- **Storage.** Your project storage needs room for the Python environment (several GB, mostly PyTorch) and, if you download it yourself, the model (about 3 GB). Don't use your home directory.
- **Time and queues.** GPU queues can be slow: in testing, batch jobs waited 5 to 16 hours, while interactive and debug partitions started within seconds to minutes. If GPUs aren't available on the day, the facilitator will use prepared outputs so you can still do the evaluation and planning exercises.