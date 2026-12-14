"""Run a small instruction model inside an allocated GPU job."""
import argparse
import platform
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

DTYPES = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}


def sync(device):
    """Wait for queued GPU work to finish so timings are accurate."""
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def device_name(device):
    if device == "cuda":
        return torch.cuda.get_device_name(0)
    return "Apple MPS" if device == "mps" else f"CPU ({platform.processor() or platform.machine()})"


def load(model_id, dtype="float16", device="cuda"):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Run inside an allocated GPU job with a compatible PyTorch environment.")
    if device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is not available on this machine. Use --device cpu.")
    if device == "cpu":
        dtype = "float32"  # half precision is slow or unsupported on many CPUs
    if device == "cuda" and dtype == "bfloat16" and torch.cuda.get_device_capability()[0] < 8:
        raise RuntimeError("bfloat16 needs an Ampere-or-newer GPU (e.g. A100). Use float16 on V100.")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=DTYPES[dtype]).to(device)
    model.eval()
    return tokenizer, model


def inputs_for(tokenizer, prompt, device="cuda"):
    """Chat-formatted input_ids and attention_mask for one user prompt."""
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                         add_generation_prompt=True, return_dict=True,
                                         return_tensors="pt").to(device)


def add_common_args(parser):
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--dtype", choices=list(DTYPES), default="float16")
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda",
                        help="cuda on HPC; mps/cpu only for no-GPU practice runs")
    parser.add_argument("--do-sample", action="store_true", help="sample instead of greedy decoding")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--seed", type=int, default=0)


def generation_kwargs(args, tokenizer):
    kwargs = {"max_new_tokens": args.max_new_tokens, "do_sample": args.do_sample,
              "pad_token_id": tokenizer.eos_token_id}
    if args.do_sample:
        kwargs.update(temperature=args.temperature, top_p=args.top_p)
    else:
        # Clear sampling defaults from the model's generation_config to avoid warnings.
        kwargs.update(temperature=None, top_p=None, top_k=None)
    return kwargs


def show_steps(tokenizer, model, prompt, inputs, temperature):
    #Print what the model actually receives and its choices for the first new token.
    text = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
    print(" 1. Text sent to the model (your prompt wrapped in the chat template) ")
    print(text)
    ids = inputs["input_ids"][0].tolist()
    print(f" 2. The same text as token IDs: {len(ids)} tokens ")
    print(ids, "\n")
    with torch.inference_mode():
        logits = model(**inputs).logits[0, -1].float()
    probs, scaled = torch.softmax(logits, -1), torch.softmax(logits / temperature, -1)
    top = torch.topk(probs, 5)
    print(" 3. Top 5 candidates for the next token ")
    print(f"{'token':<16}{'id':>8}{'probability':>14}{f'at temperature {temperature}':>26}")
    for p, i in zip(top.values.tolist(), top.indices.tolist()):
        print(f"{tokenizer.decode([i])!r:<16}{i:>8}{p:>14.1%}{scaled[i].item():>26.1%}")
    print("Greedy decoding always takes the top token; sampling (--do-sample) draws one at random by\n"
          "these probabilities. The model repeats this one token at a time to build the answer below.\n")


def main():
    parser = argparse.ArgumentParser()
    add_common_args(parser)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--show-steps", action="store_true",
                        help="print the templated prompt, its tokens and the top next-token candidates")
    args = parser.parse_args()
    torch.manual_seed(args.seed)
    tokenizer, model = load(args.model, args.dtype, args.device)
    inputs = inputs_for(tokenizer, args.prompt, args.device)
    if args.show_steps:
        show_steps(tokenizer, model, args.prompt, inputs, args.temperature)
    with torch.inference_mode():
        output = model.generate(**inputs, **generation_kwargs(args, tokenizer))
    print(f"Model: {args.model}\nDevice: {device_name(args.device)}\ndtype: {str(model.dtype).removeprefix('torch.')}\n")
    new_tokens = output[0, inputs["input_ids"].shape[-1]:]
    print(tokenizer.decode(new_tokens, skip_special_tokens=True))
    if args.show_steps:
        print(f"\n 4. The model generated {len(new_tokens)} new tokens, decoded back into the text above ")


if __name__ == "__main__":
    main()
