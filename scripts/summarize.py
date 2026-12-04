"""Summarize one or more benchmark JSONL files and optionally write an evaluation sheet."""
import argparse
import csv
import json
import statistics
from collections import defaultdict
from pathlib import Path


def read(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="benchmark JSONL files to compare")
    p.add_argument("--rubric", help="optional CSV path for a pre-filled evaluation sheet")
    args = p.parse_args()

    print("| Run | Prompt | GPU | dtype | sampling | max_new_tokens | generated tokens | mean tok/s | stdev tok/s | repeats |")
    print("|---|---|---|---|---|---:|---:|---:|---:|---:|")
    sheet = []
    for run in args.runs:
        groups = defaultdict(list)
        for record in read(run):
            groups[record["id"]].append(record)
        for prompt_id, records in groups.items():
            speeds = [r["generated_tokens_per_second"] for r in records]
            first = records[0]
            sampling = f"T={first['temperature']}" if first.get("do_sample") else "greedy"
            stdev = statistics.stdev(speeds) if len(speeds) > 1 else 0.0
            print(f"| {Path(run).name} | {prompt_id} | {first['gpu']} | {first['dtype']} | {sampling} | "
                  f"{first['max_new_tokens']} | {first['generated_tokens']} | "
                  f"{statistics.mean(speeds):.2f} | {stdev:.2f} | {len(records)} |")
            sheet.append({"run": Path(run).name, "prompt_id": prompt_id,
                          "settings": f"{first['model']} {first['dtype']} {sampling} "
                                      f"max_new_tokens={first['max_new_tokens']}",
                          "response": first["response"], "correctness_0_2": "", "completeness_0_2": "",
                          "follows_instruction_0_2": "", "unsupported_claims": "", "notes": ""})
    if args.rubric:
        with open(args.rubric, "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=list(sheet[0]))
            writer.writeheader()
            writer.writerows(sheet)
        print(f"\nWrote evaluation sheet with {len(sheet)} rows to {args.rubric}")


if __name__ == "__main__":
    main()
