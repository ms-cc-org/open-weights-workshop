# Troubleshooting and common questions

## Errors

| Symptom | Likely cause | Fix |
|---|---|---|
| `No CUDA GPU detected` | You're on the login node, or the job didn't request a GPU | Start a GPU job (`srun`, `sinteractive`, `interact` or `sbatch`) with a GPU flag |
| `torch.cuda.is_available()` prints `False` on a GPU node | CPU-only torch, or the GPU driver is older than torch's CUDA | Compare `nvidia-smi` "CUDA Version" with `torch.version.cuda`; reinstall a matching torch build or use the site's PyTorch module |
| `no kernel image is available for execution on the device` | The torch build doesn't support this GPU (often V100, `sm_70`) | Check `torch.cuda.get_arch_list()`; install a build that lists the GPU |
| Offline-mode error, or the model can't be found | `HF_HOME` is wrong or unset, the model isn't downloaded, or you can't read the folder | `echo $HF_HOME`; `ls $HF_HOME/hub`; ask the facilitator about permissions |
| `Edit the placeholder paths at the top of ...` | The `.sbatch` file still contains `<...>` values | Edit the lines between the `Edit these` markers |
| `bfloat16 needs an Ampere-or-newer GPU` | bf16 on a V100 (Bridges-2) | Expected; use `--dtype float16` |
| `QOSMinGRES` (Anvil) | Slurm didn't see a GPU request. GPU accounts reject zero-GPU jobs | Make sure the `#SBATCH` lines are at the very top, before any command, and include `--gpus-per-node=1` |
| Job sits in `PD` for a long time | The queue is busy | Use the interactive or debug partition, request a shorter `--time`, or ask for a reservation |
| `Disk quota exceeded` | The venv or model is in `$HOME` | Move them to project storage and `export HF_HOME` there |
| `Permission denied` reading the shared folder | Group permissions on it or a parent folder | Facilitator: `chmod -R g+rX` on the folder and `chmod g+x` on each parent |
| Prompt starts with `(base)` | Conda is active and hides the workshop Python | `conda deactivate`; to stop it permanently, `conda config --set auto_activate_base false` |
| Install or download stopped when you disconnected | Login session ended | Use `tmux`; rerun the command (pip and `hf download` resume) |
| Triton / FP fusion deprecation warning | Harmless notice from a library PyTorch uses | `export TRITON_DEFAULT_FP_FUSION=1` |
| `The following modules were not unloaded` (Anvil) | A "sticky" site module | Harmless |

## Questions

**Why can't I just run it on the login node?** Login nodes have no GPU and are shared by hundreds of users. Heavy work there slows everyone down and breaks site policy.

**What's the difference between `srun` and `sbatch`?** `srun --pty` (or `sinteractive`, `interact`) gives you a live session that ends if you disconnect. `sbatch` runs a script unattended and writes a log file.

**What does "open weights" mean? Is it open source?** The trained parameters can be downloaded, so you can run the model yourself. That doesn't mean the training data or code are public, and a license still applies. This model is Apache-2.0; always read the model card.

**Is 1.5B the context length?** No, it's the number of parameters (the learned numbers). Context length, how much text it can read at once, is a separate figure.

**What's a token?** A chunk of text, often part of a word. One token is roughly ¾ of an English word.

**Why is an A100 "only" about 42 tokens/s?** We send one request at a time to a small model, so the GPU is mostly waiting. Production systems batch many users together.

**Why did my answer differ from my neighbour's?** Either sampling is on (randomness), or something differs: dtype, GPU type or software version. Greedy decoding with the same setup should match.

**Why can't the model download itself?** Compute nodes usually have no internet, so the model is downloaded in advance and `HF_HUB_OFFLINE=1` makes that explicit.

**Can I use my own data?** Not sensitive or restricted data in this workshop. The model runs on a GPU in your own job, so your prompts don't go to a company. That is a main advantage of open weights for confidential research, but the workshop setup isn't approved for sensitive data, and site policies and data agreements still apply.

**Why is this model so much weaker than ChatGPT?** Size. 1.5 billion parameters at 2 bytes each is about 3 GB, which fits easily on one GPU. A 70B open model needs about 140 GB in 16-bit, so several A100s, and leading commercial models are believed to be much larger again. That is why they run as hosted services.

**Why does Qwen say "You are Qwen, created by Alibaba Cloud"?** Its chat template adds that system prompt when you don't give one. Run `run_inference.py --show-steps` to see the exact text the model receives.

**Is faster better?** No. Speed, output quality and factual accuracy are separate measures. That's why the evaluation rubric exists.
