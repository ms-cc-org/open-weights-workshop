# Evaluate the outputs

This is a teaching exercise, not a validated research benchmark. Use the same prompts and criteria when comparing runs. For each output, rate the following from 0 to 2: 0 = absent/incorrect, 1 = partial, 2 = clear and supported.

| Prompt ID | Model and settings | Correctness (verify) | Completeness | Follows instruction | Unsupported claims | Notes / evidence |
|---|---|---:|---:|---:|---|---|
| | | | | | | |

To pre-fill this table from benchmark output, run `python scripts/summarize.py RUN.jsonl [RUN2.jsonl ...] --rubric results/eval.csv` and open the CSV in a spreadsheet; each row already contains the run, prompt, settings and response.

Read the answer and check factual statements against trustworthy references. Record uncertainty and any sensitive-data concerns. Compare two outputs: which is more useful, and why? Generation time and token throughput describe performance for this small workload, not reliability, fairness, or suitability for deployment.
