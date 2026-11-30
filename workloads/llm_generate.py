"""Workload: LLM text generation, measured in tokens per second.

Loads a GPT-2 style model, then generates fixed-length completions over and
over for a fixed time. Loading the model happens before the measured section.

    python llm_generate.py --model gpt2 --seconds 30                 # real GPT-2 small on the GPU
    python llm_generate.py --model gpt2 --seconds 30 --no-kv-cache   # same, with the KV cache off
    python llm_generate.py --random-weights --tiny --device cpu --seconds 3   # no download, for a quick try

Every generation produces exactly --new-tokens tokens (no early stop), so the
amount of work per generation is fixed and runs can be compared fairly.
"""

import argparse
import sys
import time

PROMPT = "The fastest way to reduce the energy used by a graphics processor is"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default="gpt2", help="Hugging Face model name (default gpt2 = GPT-2 small)")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--seconds", type=float, default=30.0)
    parser.add_argument("--new-tokens", type=int, default=64, help="tokens generated per completion")
    parser.add_argument("--batch-size", type=int, default=1, help="completions generated side by side")
    parser.add_argument("--no-kv-cache", action="store_true", help="recompute the whole context for every token")
    parser.add_argument("--random-weights", action="store_true",
                        help="build the model with random weights instead of downloading it")
    parser.add_argument("--tiny", action="store_true", help="with --random-weights: a very small model")
    args = parser.parse_args()

    import torch
    from transformers import GPT2Config, GPT2LMHeadModel

    if args.device == "cuda" and not torch.cuda.is_available():
        print("error: PyTorch cannot see a CUDA GPU. Install the CUDA build of PyTorch, or use --device cpu.")
        return 2

    print("loading model ...", flush=True)
    if args.random_weights:
        # Same shapes as GPT-2 small (or a tiny version), random numbers inside.
        # The amount of computation is what matters for speed and power, not the words.
        config = GPT2Config(n_layer=2, n_head=2, n_embd=64) if args.tiny else GPT2Config()
        torch.manual_seed(0)
        model = GPT2LMHeadModel(config)
        prompt_ids = torch.arange(100, 114).unsqueeze(0)  # 14 arbitrary token ids
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(args.model)
        model = AutoModelForCausalLM.from_pretrained(args.model)
        prompt_ids = tokenizer(PROMPT, return_tensors="pt").input_ids

    model = model.to(args.device).eval()
    prompt_ids = prompt_ids.repeat(args.batch_size, 1).to(args.device)
    attention_mask = torch.ones_like(prompt_ids)
    eos = model.config.eos_token_id

    def generate() -> int:
        with torch.inference_mode():
            out = model.generate(
                prompt_ids,
                attention_mask=attention_mask,
                max_new_tokens=args.new_tokens,
                min_new_tokens=args.new_tokens,   # never stop early
                do_sample=False,                  # greedy: same result every time
                use_cache=not args.no_kv_cache,
                pad_token_id=eos,
            )
        if args.device == "cuda":
            torch.cuda.synchronize()  # wait until the GPU has really finished
        return (out.shape[1] - prompt_ids.shape[1]) * out.shape[0]

    generate()  # untimed first call: lets the libraries initialise
    if args.device == "cuda":
        print(f"device: {torch.cuda.get_device_name(0)}", flush=True)

    print("WATTLAB_BEGIN", flush=True)
    start = time.perf_counter()
    tokens = 0
    completions = 0
    while time.perf_counter() - start < args.seconds:
        tokens += generate()
        completions += 1
    elapsed = time.perf_counter() - start
    print("WATTLAB_END", flush=True)

    print(
        f"model={args.model if not args.random_weights else 'random-weights'} "
        f"kv_cache={'off' if args.no_kv_cache else 'on'} batch={args.batch_size} "
        f"completions={completions} tokens={tokens} elapsed={elapsed:.3f}s"
    )
    print(f"tokens_per_s: {tokens / elapsed:.3f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
