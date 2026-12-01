"""Run a small instruction model inside an allocated GPU job."""
import argparse
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(model_id):
    if not torch.cuda.is_available():
        raise RuntimeError("No CUDA GPU detected. Run inside an allocated GPU job with a compatible PyTorch environment.")
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float16).to("cuda")
    model.eval()
    return tokenizer, model


def inputs_for(tokenizer, prompt):
    return tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True,
                                         add_generation_prompt=True, return_tensors="pt").to("cuda")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    args = parser.parse_args()
    tokenizer, model = load(args.model)
    inputs = inputs_for(tokenizer, args.prompt)
    with torch.inference_mode():
        output = model.generate(inputs, max_new_tokens=args.max_new_tokens, do_sample=False,
                                pad_token_id=tokenizer.eos_token_id)
    print(f"Model: {args.model}\nGPU: {torch.cuda.get_device_name(0)}\n")
    print(tokenizer.decode(output[0, inputs.shape[-1]:], skip_special_tokens=True))


if __name__ == "__main__":
    main()
