"""Measure generation latency for JSONL prompts; load time and warm-up are excluded."""
import argparse
import json
import os
import platform
import socket
import time
from pathlib import Path
import torch
import transformers
from run_inference import add_common_args, device_name, generation_kwargs, inputs_for, load, sync


def main():
    p = argparse.ArgumentParser()
    add_common_args(p)
    p.add_argument("--prompts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--repeats", type=int, default=3, help="timed generations per prompt")
    args = p.parse_args()
    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    torch.manual_seed(args.seed)
    start = time.perf_counter()
    tokenizer, model = load(args.model, args.dtype, args.device)
    sync(args.device)
    load_seconds = time.perf_counter() - start
    gen_kwargs = generation_kwargs(args, tokenizer)

    # Warm-up: one short, untimed generation so one-time GPU setup costs
    # are not counted in the first prompt's speed.
    warmup = inputs_for(tokenizer, rows[0]["prompt"], args.device)
    with torch.inference_mode():
        model.generate(**warmup, **{**gen_kwargs, "max_new_tokens": 8})
    sync(args.device)

    run_info = {"model": args.model, "device": args.device, "gpu": device_name(args.device),
                "hostname": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                "python": platform.python_version(), "torch": torch.__version__, "cuda": torch.version.cuda,
                "transformers": transformers.__version__, "dtype": str(model.dtype).removeprefix("torch."),
                "do_sample": args.do_sample, "temperature": args.temperature if args.do_sample else None,
                "top_p": args.top_p if args.do_sample else None, "seed": args.seed,
                "max_new_tokens": args.max_new_tokens, "load_seconds": load_seconds}
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for row in rows:
            inputs = inputs_for(tokenizer, row["prompt"], args.device)
            input_tokens = int(inputs["input_ids"].shape[-1])
            for repeat in range(args.repeats):
                if args.device == "cuda":
                    torch.cuda.reset_peak_memory_stats()
                sync(args.device)
                start = time.perf_counter()
                with torch.inference_mode():
                    result = model.generate(**inputs, **gen_kwargs)
                sync(args.device)
                elapsed = time.perf_counter() - start
                generated = result[0, input_tokens:]
                peak_gb = torch.cuda.max_memory_allocated() / 1e9 if args.device == "cuda" else None
                record = {"id": row["id"], "repeat": repeat, "prompt": row["prompt"], **run_info,
                          "input_tokens": input_tokens, "generated_tokens": int(generated.shape[-1]),
                          "generation_seconds": elapsed,
                          "generated_tokens_per_second": len(generated) / elapsed,
                          "peak_gpu_memory_gb": round(peak_gb, 3) if peak_gb is not None else None,
                          "response": tokenizer.decode(generated, skip_special_tokens=True)}
                file.write(json.dumps(record, ensure_ascii=False) + "\n")
                print(f"{row['id']} [{repeat + 1}/{args.repeats}]: "
                      f"{record['generated_tokens_per_second']:.2f} tokens/s")
    print(f"Saved {len(rows) * args.repeats} records to {output}")


if __name__ == "__main__":
    main()
