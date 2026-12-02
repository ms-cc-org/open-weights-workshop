# Participant guide

## Before the workshop

Confirm your ACCESS ID, the specific system account, project membership, multifactor authentication, and the approved GPU resource. Verify you can sign in. Your facilitator will confirm the access route, software environment and the shared folder where the model is pre-staged. Bring only public or synthetic data.

## During the workshop

1. Sign in, locate the workshop files and obtain a GPU compute session as instructed in `docs/systems.md`. Check `nvidia-smi`.
2. Activate the tested Python environment, point at the staged model (`export HF_HOME=...` and `export HF_HUB_OFFLINE=1`) and run a short prompt with `scripts/run_inference.py --prompt '...'`. Notice the model ID, device, dtype and output.
3. Run the benchmark twice, changing one setting, and save to two different output paths:
   ```bash
   python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 64  --output results/run-64.jsonl
   python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 --output results/run-128.jsonl
   python scripts/summarize.py results/run-64.jsonl results/run-128.jsonl --rubric results/eval.csv
   ```
   Each prompt is timed three times (`--repeats`) after an untimed warm-up. The summary shows the mean and spread of generated tokens per second. Model loading is recorded separately and is excluded from throughput. Other settings to try: `--dtype bfloat16` (A100 only) or `--do-sample --temperature 0.7`.
4. Evaluate the responses in `results/eval.csv` using `docs/evaluation.md`. A faster answer is not necessarily a better or correct answer. Check factual claims against reliable sources.
5. Draft a resource estimate: number of GPUs × wall-clock hours × number of concurrent jobs, plus preparation and contingency. `peak_gpu_memory_gb` in the results shows whether the model could share a GPU. This is an initial GPU-hour estimate, not necessarily the site's billed service units. Confirm accounting, queue policies and capacity with the resource provider.

## Leave with

A saved pair of benchmark runs, an evaluation table, a draft use case and an allocation planning estimate. Do not upload outputs containing private data or credentials.
