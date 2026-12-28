"""Generate text with a Qwen3.5/Qwen3.8 model loaded from GGUF or HF checkpoints (no KV cache)."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import sys
import time

import torch
from tokenizers.decoders import DecodeStream

from asteria_flux.generate import generate, validate_sampling
from asteria_flux.models.qwen3_5 import load_model
from asteria_flux.models.qwen3_5 import Qwen3_5TextConfig



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group()
    sources.add_argument("--gguf", type=Path, help="GGUF weight file")
    sources.add_argument("--hf", type=Path, help="Local Transformers checkpoint directory")
    parser.add_argument("--config", type=Path, help="Optional config; defaults to GGUF metadata or HF checkpoint config")
    prompts = parser.add_mutually_exclusive_group(required=True)
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompt-file", type=Path)
    parser.add_argument("--raw-prompt", action="store_true", help="Plain completion; do not apply chat template")
    parser.add_argument("--system", help="Optional system message in chat mode")
    parser.add_argument("--thinking", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--reasoning-effort", choices=["low", "medium", "xhigh"], default="medium")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.0, help="0 = greedy; >0 = sampling")
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eos-token-id", type=int, action="append", help="Override EOS IDs; repeatable")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--dtype", choices=["float32", "bfloat16", "float16"], default="float32")
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--dequant-library", type=Path, help="Optional ggml C decoder library")
    parser.add_argument("--stream", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--output", type=Path, help="Save text, tokens, generation settings and timings as JSON")
    args = parser.parse_args()
    try:
        validate_sampling(args.max_new_tokens, args.temperature, args.top_k, args.top_p, args.repetition_penalty)
        if args.threads <= 0:
            raise ValueError("--threads must be positive")
        if args.raw_prompt and (args.system is not None or args.thinking):
            raise ValueError("--system/--thinking apply only in chat mode")
    except ValueError as error:
        parser.error(str(error))
    if args.hf is not None and args.dequant_library is not None:
        parser.error("--dequant-library applies only to GGUF")
    source = args.hf if args.hf is not None else args.gguf or Path(
        "data/models/ISTA-DASLab/Qwen3.8-27B-GSQ-RCO-GGUF/Qwen3.8-27B-GSQ-RCO-IQ2_XS.gguf")
    weight_format = "hf" if args.hf is not None else "gguf"
    config_path = args.config or (source if weight_format == "hf" else None)
    torch.set_num_threads(args.threads)
    prompt = args.prompt if args.prompt is not None else args.prompt_file.read_text(encoding="utf-8")
    print(f"Reading tokenizer from {weight_format}...", file=sys.stderr, flush=True)
    if weight_format == "gguf":
        from asteria_flux.models.qwen3_5.tokenization_gguf import GGUFTokenizer
        tokenizer = GGUFTokenizer.from_gguf(source)
    else:
        from asteria_flux.models.qwen3_5.tokenization_hf import HFTokenizer
        tokenizer = HFTokenizer(source)
    rendered = prompt if args.raw_prompt else tokenizer.render_chat(
        prompt, system=args.system, enable_thinking=args.thinking, reasoning_effort=args.reasoning_effort,
    )
    prompt_ids = tokenizer.encode(rendered)
    config = (Qwen3_5TextConfig.from_gguf(source) if config_path is None
              else Qwen3_5TextConfig.from_pretrained(config_path))
    if not prompt_ids or len(prompt_ids) + args.max_new_tokens > config.max_position_embeddings:
        parser.error("Empty tokenized prompt or requested generation exceeds context limit")
    if tokenizer.vocab_size != config.vocab_size:
        parser.error("Tokenizer vocabulary does not match model config")
    eos_ids = set(args.eos_token_id) if args.eos_token_id else tokenizer.eos_token_ids
    if any(i < 0 or i >= config.vocab_size for i in eos_ids):
        parser.error("EOS token ID outside model vocabulary")
    start = time.perf_counter()
    def progress(i, total, name):
        if i == 1 or i % 128 == 0 or i == total:
            print(f"Loaded {i}/{total}: {name}", file=sys.stderr, flush=True)
    model, audit = load_model(source, config_path, format=weight_format, device=args.device,
                                    dtype=getattr(torch, args.dtype), dequant_library=args.dequant_library,
                                    progress=progress)
    load_seconds = time.perf_counter() - start
    stream = DecodeStream(skip_special_tokens=True)
    emitted = []
    def on_token(token_id):
        if args.stream:
            chunk = stream.step(tokenizer.backend, token_id)
            if chunk:
                emitted.append(chunk)
                print(chunk, end="", flush=True)
    print(f"Generating from {len(prompt_ids)} input tokens (full-prefix recomputation)...", file=sys.stderr, flush=True)
    result = generate(model, torch.tensor([prompt_ids], dtype=torch.long),
                      max_new_tokens=args.max_new_tokens, eos_token_ids=eos_ids,
                      temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                      repetition_penalty=args.repetition_penalty, seed=args.seed, on_token=on_token)
    text = tokenizer.decode(result.generated_token_ids)
    if args.stream:
        prefix = "".join(emitted)
        # Flush any final incomplete UTF-8 bytes using batch decoder replacement behavior.
        if not text.startswith(prefix):
            raise RuntimeError("Incremental decoding disagrees with final decoding")
        print(text[len(prefix):])
    else:
        print(text)
    count = len(result.generated_token_ids)
    speed = count / result.generation_seconds if result.generation_seconds > 0 else 0
    print(f"\nfinish_reason={result.finish_reason}; generated={count}; {speed:.2f} tokens/s", file=sys.stderr)
    if args.output:
        report = asdict(result) | {
            "text": text, "prompt": prompt, "rendered_prompt": rendered,
            "format": audit["format"], "checkpoint_path": audit["checkpoint_path"],
            "gguf_path": audit.get("gguf_path"), "file_bytes": audit["file_bytes"],
            "device": args.device, "dtype": args.dtype, "load_seconds": load_seconds,
            "tokens_per_second": speed, "eos_token_ids": sorted(eos_ids),
            "settings": {key: getattr(args, key) for key in (
                "max_new_tokens", "temperature", "top_k", "top_p", "repetition_penalty",
                "seed", "raw_prompt", "thinking", "reasoning_effort",
            )},
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
