# Participant guide

## Before the workshop

Confirm your ACCESS ID, the specific system account, project membership, multifactor authentication, and the approved GPU resource. Verify you can sign in. Your facilitator will confirm the access route, software environment and whether model files are pre-staged. Bring only public or synthetic data.

## During the workshop

1. Sign in, locate the workshop files and obtain a GPU compute session as instructed. Check `nvidia-smi`.
2. Activate the tested Python environment and run a short prompt with `scripts/run_inference.py`. Notice the model ID, device and output.
3. Run the benchmark twice, changing one setting, for example `--max-new-tokens 64` then `128`, and saving to two different output paths. Inspect the JSONL records. Compare actual generated token counts, elapsed generation time and generated tokens per second. Model loading is recorded separately and is excluded from throughput.
4. Evaluate the responses with `docs/evaluation.md`. A faster answer is not necessarily a better or correct answer. Check factual claims against reliable sources.
5. Draft a resource estimate: number of GPUs × wall-clock hours × number of concurrent jobs, plus preparation and contingency. This is an initial GPU-hour estimate, not necessarily the site's billed service units. Confirm accounting, queue policies and capacity with the resource provider.

## Leave with

A saved pair of benchmark runs, an evaluation table, a draft use case and an allocation planning estimate. Do not upload outputs containing private data or credentials.
