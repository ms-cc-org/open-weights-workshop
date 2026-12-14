# Participant guide

## Before the workshop

Confirm your ACCESS ID, the specific system account, project membership, multifactor authentication, and the approved GPU resource. Verify you can sign in. Your facilitator will confirm the access route, software environment and the shared folder where the model is pre-staged. Bring only public or synthetic data.

Running the model yourself means your prompts stay on a GPU in your own job instead of going to a company. That is a main reason researchers choose open weights for confidential material. The workshop setup is still not approved for sensitive data, so use public or synthetic prompts today.

## During the workshop

1. Sign in, locate the workshop files and obtain a GPU compute session as instructed in `docs/systems.md`. Check `nvidia-smi`.
2. Load Python, activate the tested environment and point at the staged model. Replace the `<ANGLE_BRACKETS>` values with the ones from your [Delta](setup-delta.md) or [Anvil](setup-anvil.md) setup, or the shared paths your facilitator gives you:
   ```bash
   module load <PYTHON_MODULE>             # e.g. python/3.13.5-gcc13.3.1 on Delta, python/3.9.5 on Anvil
   source <WORKSHOP_ENV>/bin/activate      # the ow-env folder built during setup
   export HF_HOME=<HF_HOME>                # the hf-cache folder holding the downloaded model
   export HF_HUB_OFFLINE=1
   python scripts/run_inference.py --prompt 'Explain reproducibility in research in two sentences.'
   ```
   Notice the model ID, device, dtype and output.

   Now see what happens to the request. Run the same prompt with `--show-steps`:
   ```bash
   python scripts/run_inference.py --show-steps --prompt 'Explain reproducibility in research in two sentences.'
   ```
   It prints four things before and after the answer:
   1. **The exact text sent to the model.** Your prompt is wrapped in a chat template. Qwen2.5's template also adds a system prompt you did not write ("You are Qwen, created by Alibaba Cloud. You are a helpful assistant."). Commercial chatbots add hidden instructions too; here you can read them.
   2. **The prompt as token IDs, and how many there are.** The model only sees numbers. Chatbot services charge and limit by these tokens.
   3. **The top 5 candidates for the next token**, with their probabilities, and how they change at the `--temperature` setting. Greedy decoding always takes the top one; `--do-sample` draws one at random by these probabilities (after `--top-p` keeps only the most likely candidates). A lower temperature sharpens the choice, a higher one flattens it. This is why sampled answers vary between runs, and why a fluent answer can still be wrong: the model picks likely words, not checked facts.
   4. **How many tokens were generated.** The answer was built by repeating step 3 one token at a time, then turning the tokens back into text.

   Try `--temperature 1.5` or a different prompt and watch the probabilities change.
3. Run the benchmark twice, changing one setting, and save to two different output paths:
   ```bash
   python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 64  --output results/run-64.jsonl
   python scripts/benchmark.py --prompts data/prompts.jsonl --max-new-tokens 128 --output results/run-128.jsonl
   python scripts/summarize.py results/run-64.jsonl results/run-128.jsonl --rubric results/eval.csv
   ```
   Each prompt is timed three times (`--repeats`) after an untimed warm-up. The summary shows the mean and spread of generated tokens per second. Model loading is recorded separately and is excluded from throughput. Other settings to try: `--dtype bfloat16` (A100 only) or `--do-sample --temperature 0.7`.
4. Evaluate the responses in `results/eval.csv` using `docs/evaluation.md`. A faster answer is not necessarily a better or correct answer. Check factual claims against reliable sources.
5. Draft a resource estimate: number of GPUs × wall-clock hours × number of concurrent jobs, plus preparation and contingency. `peak_gpu_memory_gb` in the results shows whether the model could share a GPU. To scale up, start from the model size: 16-bit weights take about 2 bytes per parameter, so this 1.5B model needs about 3 GB, while a 70B model needs about 140 GB, more than three 40 GB A100s before any working memory. This is why large models need several GPUs and why commercial chatbots are hosted services. This is an initial GPU-hour estimate, not necessarily the site's billed service units. Confirm accounting, queue policies and capacity with the resource provider.

## Leave with

A saved pair of benchmark runs, an evaluation table, a draft use case and an allocation planning estimate. Do not upload outputs containing private data or credentials.
