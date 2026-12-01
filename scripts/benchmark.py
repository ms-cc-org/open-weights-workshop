"""Measure generation latency for JSONL prompts; load time is separate."""
import argparse
import json
import platform
import time
from pathlib import Path
import torch
import transformers
from run_inference import inputs_for, load


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--prompts", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--max-new-tokens", type=int, default=128)
    args = p.parse_args()
    rows = [json.loads(line) for line in Path(args.prompts).read_text().splitlines() if line.strip()]
    start = time.perf_counter()
    tokenizer, model = load(args.model)
    torch.cuda.synchronize()
    load_seconds = time.perf_counter() - start
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as file:
        for row in rows:
            inputs = inputs_for(tokenizer, row["prompt"])
            torch.cuda.synchronize()
            start = time.perf_counter()
            with torch.inference_mode():
                result = model.generate(inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                        pad_token_id=tokenizer.eos_token_id)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            generated = result[0, inputs.shape[-1]:]
            record = {"id": row["id"], "prompt": row["prompt"], "model": args.model,
                      "gpu": torch.cuda.get_device_name(0), "python": platform.python_version(),
                      "torch": torch.__version__, "transformers": transformers.__version__,
                      "dtype": "float16", "do_sample": False, "max_new_tokens": args.max_new_tokens,
                      "input_tokens": int(inputs.shape[-1]), "generated_tokens": int(generated.shape[-1]),
                      "load_seconds": load_seconds, "generation_seconds": elapsed,
                      "generated_tokens_per_second": len(generated) / elapsed,
                      "response": tokenizer.decode(generated, skip_special_tokens=True)}
            file.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{row['id']}: {record['generated_tokens_per_second']:.2f} tokens/s")
    print(f"Saved {len(rows)} records to {output}")


if __name__ == "__main__":
    main()
