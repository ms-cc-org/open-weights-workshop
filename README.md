# Open-Weight Language Models on ACCESS HPC Resources

A hands-on workshop for researchers on running, benchmarking, and evaluating an open-weight language model using GPU resources on Bridges-2 and NCSA Delta. **Draft for instructor testing; not yet validated on either system.**

## What you will learn

By the end, participants should be able to:

1. Explain what open model weights make possible and recognize that licenses and data policies still apply.
2. Request a GPU through Slurm and run inference on a compute node.
3. Record model, hardware, runtime, token count and generation parameters; calculate approximate generated tokens per second.
4. Apply a small research-oriented evaluation rubric and explain why speed, output quality and factual accuracy are different measures.
5. Identify what information is needed for an ACCESS allocation request and estimate the GPU time for an initial test.

## Workshop at a glance

Designed for a 3-hour facilitated session. Participants need basic shell/Python familiarity, an ACCESS account, system access, and an approved GPU allocation or approved workshop arrangement. Queue wait times and individual onboarding can be significant. Confirm a reservation or prepared fallback before promising hands-on GPU access to everyone.

| Time | Activity | Evidence |
|---|---|---|
| 0–20 min | Open weights, use cases, licensing and privacy | Identify a use case and constraints |
| 20–45 min | ACCESS, Slurm, resource selection | Identify account, GPU and job |
| 45–75 min | Launch a small model and generate an answer | Saved output and run metadata |
| 75–105 min | Compare inference settings | Two measured runs |
| 105–145 min | Evaluate outputs against a rubric | Completed evaluation table |
| 145–165 min | Resource planning and research applications | Draft resource estimate |
| 165–180 min | Debrief | Next-step plan |

If queues do not start in time, use the instructor's previously captured outputs and evaluation examples; do not promise interactive execution until tested.

## Start here

1. Read [participant guide](docs/participant-guide.md) and [system setup](docs/systems.md).
2. In an authorized GPU job, install dependencies in a site-supported environment and run `python scripts/run_inference.py --prompt 'Explain reproducibility in research in two sentences.'`.
3. Run the benchmark: `python scripts/benchmark.py --prompts data/prompts.jsonl --output results/run.jsonl`.
4. Review generated answers using [evaluation guide](docs/evaluation.md). Never put sensitive or restricted data in workshop prompts.
5. See [facilitator plan](docs/facilitator.md) for prerequisites, division of work, capacity and readiness checks.

## Design and status

Default model: `Qwen/Qwen2.5-1.5B-Instruct`, a small instruction model. It is **1.5 billion parameters**, not a 1.5-billion-token context window. Check the model card and license before use. The model is downloaded from Hugging Face and is not included; network access, storage, package availability and CUDA/PyTorch compatibility must be confirmed on each system. The scripts execute local inference in a job; they do not deploy a public or persistent API service.

Bridges-2 and Delta instructions are initial examples. **“Delta 2” needs confirmation:** NCSA Delta and DeltaAI are distinct resources with distinct accounts and queues; this draft uses Delta, not DeltaAI. Verify the exact allocation and site policy before use.

## Sources

- [Bridges-2 user guide](https://www.psc.edu/resources/bridges-2/user-guide/)
- [NCSA Delta running jobs](https://docs.ncsa.illinois.edu/systems/delta/en/latest/user_guide/running_jobs.html)
- [NCSA DeltaAI running jobs](https://docs.ncsa.illinois.edu/systems/deltaai/en/latest/user-guide/running-jobs.html)
- [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
- [ACCESS allocations](https://allocations.access-ci.org/)
