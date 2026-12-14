# Open-Weight Language Models on ACCESS HPC Resources

A hands-on workshop for researchers on running, benchmarking, and evaluating an open-weight language model using GPU resources on NCSA Delta, Purdue Anvil and PSC Bridges-2.

Researchers use commercial chatbots as black boxes. In this workshop you run an open-weight model yourself on a GPU, see exactly what happens to a request, learn why answers vary and can be wrong, and leave knowing what it would take to use open models in your research.

**Status:** the full workflow (environment, model download, GPU inference, benchmarks, evaluation sheet) has been tested on **Delta** and **Anvil** (A100-40GB, 2026-12-03) and can be executed by following the step-by-step guides below. Bridges-2 is not yet tested. See the verification log in the [facilitator plan](docs/facilitator.md).

**Development branch:** `technical-validation` is the branch currently in development and holds the tested guides and scripts. Until it is merged into `main`, clone it explicitly:

```bash
git clone -b technical-validation https://github.com/ms-cc-org/open-weights-workshop.git
```

## What you will learn

By the end, participants should be able to:

1. Explain what open model weights make possible, including keeping prompts on hardware you control, and recognize that licenses and data policies still apply.
2. Request a GPU through Slurm and run inference on a compute node.
3. Describe what happens to a request: the chat template, tokens, next-token probabilities and how sampling picks one.
4. Record model, hardware, runtime, token count and generation parameters; calculate approximate generated tokens per second.
5. Apply a small research-oriented evaluation rubric and explain why speed, output quality and factual accuracy are different measures.
6. Identify what information is needed for an ACCESS allocation request and estimate the GPU time for an initial test.

## Workshop at a glance

Designed for a 3-hour facilitated session. No prior HPC or Python experience is assumed: the setup guides give every command and what you should see. Participants need an ACCESS account, system access, and an approved GPU allocation or approved workshop arrangement. Queue wait times and individual onboarding can be significant. Confirm a reservation or prepared fallback before promising hands-on GPU access to everyone.

| Time | Activity | Evidence |
|---|---|---|
| 0–20 min | Open weights, use cases, licensing and privacy | Identify a use case and constraints |
| 20–45 min | ACCESS, Slurm, resource selection | Identify account, GPU and job |
| 45–75 min | Launch a small model, generate an answer and see what happens to the request | Saved output and run metadata |
| 75–105 min | Compare inference settings | Two measured runs |
| 105–145 min | Evaluate outputs against a rubric | Completed evaluation table |
| 145–165 min | Resource planning and research applications | Draft resource estimate |
| 165–180 min | Debrief | Next-step plan |

If queues do not start in time, use the instructor's previously captured outputs and evaluation examples; do not promise interactive execution until tested.

## Start here

1. Follow the step-by-step guide for your system: [NCSA Delta](docs/setup-delta.md) or [Purdue Anvil](docs/setup-anvil.md). Each covers logging in, building the Python environment from `requirements.txt`, downloading the model, and running on a GPU interactively and as a batch job. For Bridges-2 and general notes, see [system setup](docs/systems.md).
2. Work through the exercises in the [participant guide](docs/participant-guide.md): a first answer with `scripts/run_inference.py`, two benchmark runs with `scripts/benchmark.py`, and an evaluation sheet with `scripts/summarize.py --rubric results/eval.csv`.
3. Score the answers using the [evaluation guide](docs/evaluation.md), which includes a worked example from the validation runs. Never put sensitive or restricted data in workshop prompts.
4. If something goes wrong, check [troubleshooting](docs/troubleshooting.md).
5. Facilitators: see the [facilitator plan](docs/facilitator.md) for prerequisites, division of work, capacity and readiness checks.

Before running a batch job, replace the `<ANGLE_BRACKET>` placeholders between the `Edit these` markers in the `slurm/*.sbatch` file (`<PYTHON_MODULE>`, and the paths for `WORKSHOP_ENV` and `HF_HOME`). The job stops with a message if any are left.

## Why run an open model yourself?

- **You can see inside.** With `--show-steps`, `scripts/run_inference.py` prints the exact text the model receives (including a default system prompt the chat template adds without being asked), that text as tokens, and the model's top candidates for the next word with their probabilities. Commercial chatbots also add hidden instructions and charge and limit by tokens; here you can see both.
- **Your prompts stay with you.** The model runs on a GPU in your own job. Prompts and outputs are not sent to a company, logged by a vendor or used to train someone else's model. For research with confidential material, this is a main reason to choose open weights. In this workshop, still use only public or synthetic prompts: the shared workshop setup is not approved for sensitive data, and for real projects your institution's data policies and the site's rules decide which systems may hold that data.
- **Size explains the gap.** The workshop model is small and noticeably weaker than Claude or ChatGPT or Gemini. Its memory use follows from its size: 1.5 billion parameters at 2 bytes each (16-bit) is about 3 GB, which matches the 3.1 GB measured on the A100. A 70-billion-parameter model in 16-bit needs about 140 GB for the weights alone, more than three 40 GB A100s and in practice a full multi-GPU node once working memory is included. Leading commercial models are not published but are believed to be much larger again. That is why they are offered as hosted services, and it is what an allocation request to run a large open model on ACCESS has to cover. Compressed (quantized) 8-bit or 4-bit versions cut memory by about one half or three quarters, usually at some cost in quality.

## Design and status

Default model: `Qwen/Qwen2.5-1.5B-Instruct`, a small instruction model. It is **1.5 billion parameters**, not a 1.5-billion-token context window. Check the model card and license before use. The model is downloaded from Hugging Face and is not included; network access, storage, package availability and CUDA/PyTorch compatibility must be confirmed on each system. The scripts execute local inference in a job; they do not deploy a public or persistent API service.

One `requirements.txt` is used on every site (torch 2.8.0, transformers 4.57.6). Delta and Anvil instructions are tested; Bridges-2 instructions are initial examples.

## Sources

- [Bridges-2 user guide](https://www.psc.edu/resources/bridges-2/user-guide/)
- [NCSA Delta running jobs](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html)
- [Purdue Anvil user guide](https://www.rcac.purdue.edu/knowledge/anvil)
- [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [ACCESS allocations](https://allocations.access-ci.org/)
