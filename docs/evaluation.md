# Evaluate the outputs

This is a teaching exercise, not a validated research benchmark. Use the same prompts and criteria when comparing runs. For each output, rate the following from 0 to 2: 0 = absent/incorrect, 1 = partial, 2 = clear and supported.

| Prompt ID | Model and settings | Correctness (verify) | Completeness | Follows instruction | Unsupported claims | Notes / evidence |
|---|---|---:|---:|---:|---|---|
| | | | | | | |

To pre-fill this table from benchmark output, run `python scripts/summarize.py RUN.jsonl [RUN2.jsonl ...] --rubric results/eval.csv` and open the CSV in a spreadsheet; each row already contains the run, prompt, settings and response. Greedy runs get one row per prompt (`sample` = `all`, since the repeats are identical); sampled runs (`--do-sample`) get one row per sample, so you can score each of them.

Read the answer and check factual statements against trustworthy references. Record uncertainty and any sensitive-data concerns. Compare two outputs: which is more useful, and why? Generation time and token throughput describe performance for this small workload, not reliability, fairness, or suitability for deployment.

## Worked example: validation runs

Draft scores from the 2026-12-03 runs on Delta (job 24906790) and Anvil (job 22542420), both on an A100-40GB. The model is `Qwen/Qwen2.5-1.5B-Instruct`.

The three prompts, from `data/prompts.jsonl`:

- **reproducibility:** "In three sentences, explain why reproducibility matters in computational research."
- **data_quality:** "List three checks to perform before analyzing a new environmental dataset. Give one sentence for each."
- **uncertainty:** "A study finds a correlation between two variables. Explain two reasons why that does not establish causation."

How to read the settings:

- **fp16 / bf16:** the number format the model runs in. They can change the wording slightly.
- **64 / 128 tokens:** the most the model may write, roughly 48 or 96 words. An answer that reaches the limit stops mid-sentence.
- **Greedy:** the default; the same answer every time. Each greedy row covers all 3 repeats, which were identical.
- **Sampling:** some randomness, so each repeat gives a different answer. These rows give a score range across 3 samples.

Each note says what was asked, what the answer we got, and why that earned the score.

| Prompt ID | Model and settings | Correctness (verify) | Completeness | Follows instruction | Unsupported claims | Notes / evidence |
|---|---|---:|---:|---:|---|---|
| reproducibility | fp16, 64 tokens | 2 | 1 | 1 | None | **Asked:** three sentences. **Got:** one full sentence, then the answer stops mid-sentence at the 64-token limit ("…collaboration and innovation across different disciplines", with no full stop). **Why:** what it says is accurate (Correctness 2), but only about 1½ of the 3 sentences exist (Completeness 1, Follows 1). Same text on Delta and Anvil. |
| reproducibility | fp16, 128 tokens | 2 | 2 | 2 | None | **Asked:** three sentences. **Got:** exactly three complete sentences: others can verify results; sharing code, data and methods builds transparency; replication finds errors and biases. **Why:** accurate, complete and in the requested form. It's the 64-token answer plus the missing ending, so the only difference is the extra room. Same text on Delta and Anvil. |
| reproducibility | bf16, 128 tokens | 2 | 2 | 2 | None | **Asked:** three sentences. **Got:** three complete sentences making the same points as fp16, in different words (for example "build upon them" instead of "obtained from experiments or simulations"). **Why:** accurate, complete and in the requested form. Delta and Anvil differ by a few words ("the process" vs "the research process"); the meaning and scores are the same. |
| data_quality | fp16, 64 tokens | 2 | 1 | 1 | None | **Asked:** three checks, one sentence each. **Got:** (1) verify the source, (2) check for missing data, and (3) "Evaluate whether the data meets the required standards of accuracy, completeness, and", which stops 3 tokens short of the end. **Why:** what it says is accurate, but check 3 is unfinished (Completeness 1, Follows 1). |
| data_quality | fp16, 128 tokens | 2 | 1 | 2 | None | **Asked:** three checks for an *environmental* dataset. **Got:** the same three checks, now finished ("…and consistency."). **Why:** Follows 2, because it's a list of three with one sentence each. Completeness 1, because the checks would fit any dataset: nothing about units, sensor calibration, or time and location coverage. Check 3 ("assess data quality") just restates the task. |
| data_quality | bf16, 128 tokens | 2 | 1 | 2 | None | **Asked:** three checks for an environmental dataset. **Got:** the same three generic checks with small wording changes ("missing or corrupted" instead of "missing or incomplete"; "data quality metrics" instead of "data quality"). **Why:** the scores and reasons are the same as the fp16 row. Delta and Anvil word check 3 slightly differently. |
| uncertainty | fp16, 64 tokens | 2 | 1 | 1 | None | **Asked:** two reasons a correlation doesn't prove causation. **Got:** a correct introduction saying the link "could be due to another variable or chance", then it stops at "Here are two reasons why a correlation alone does". **Why:** accurate, and it hints at both reasons, but the promised list never starts (Completeness 1, Follows 1). |
| uncertainty | fp16, 128 tokens | 2 | 1 | 1 | None | **Asked:** two reasons. **Got:** the same introduction, then reason 1, confounding variables, with an example (ice cream sales and temperature). It stops mid-example, at the limit again. **Why:** reason 1 is correct, but reason 2 never appears (Completeness 1, Follows 1). Even 128 tokens is too short for this prompt. |
| uncertainty | bf16, 128 tokens | 2 | 1 | 1 | None | **Asked:** two reasons. **Got:** the same structure as fp16, but with a different example for confounding: ice cream sales and drownings. It stops mid-example at the limit. **Why:** the same as the fp16 row: one correct reason, the second missing. Same text on Delta and Anvil. |
| reproducibility | fp16, 128 tokens, sampling (Delta, 3 samples) | 2 | 2 | 0–2 | None | **Asked:** three sentences. **Got:** three different answers, all accurate and complete. **Why the range:** sample 1 has exactly three sentences (Follows 2); sample 2 is a numbered list, "Building Trust / Validation of Results / Efficiency and Standardization", not sentences (0); sample 3 has four sentences (1). The randomness changed the *format* more than the content. |
| data_quality | fp16, 128 tokens, sampling (Delta, 3 samples) | 2 | 1–2 | 0–2 | None | **Asked:** three checks for an environmental dataset, one sentence each. **Got:** sample 1 squeezes three checks into one sentence with no list (Completeness 1, Follows 0). Sample 2 gives three listed checks on format, metadata, and errors or outliers, but they're generic (1, 2). Sample 3 gives three listed checks, including comparing against "established environmental measurement protocols", the only answer in any run specific to environmental data (2, 2). |
| uncertainty | fp16, 128 tokens, sampling (Delta, 3 samples) | 1–2 | 1 | 1 | Yes, in 2 of 3 samples (see notes) | **Asked:** two reasons. **Got:** all three samples reach the limit before a second reason (Completeness 1, Follows 1). **Correctness range:** sample 1 explains confounding correctly (2). Sample 2 gives "Causation implies correlation" as a reason, which doesn't explain why correlation fails to prove causation (1). Sample 3's example says ice cream sales lead to beach visits, which confuses the cause with the hidden factor (1). The greedy answers had neither mistake. |