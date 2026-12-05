"""
Base GPT-2 Inference CLI (KV-Cached Streaming Generation on CPU or GPU).

Usage:
  # Single prompt continuation (default: checkpoints/gpt2_50m/pretrain_bf16.pt):
  python infer.py "tar -xzf "

  # Specify checkpoint and sampling parameters:
  python infer.py -c checkpoints/gpt2_15m/pretrain_bf16.pt --max-tokens 64 --temp 0.7 "How to check disk usage in Linux:"

  # Interactive warm REPL (model stays loaded in RAM):
  python infer.py --repl
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from models import build_model
from tokenizer import LinuxTokenizer

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_TOKENIZER = BASE_DIR / "artifacts" / "tokenizer.json"
DEFAULT_CHECKPOINT = BASE_DIR / "checkpoints" / "gpt2_50m" / "pretrain_bf16.pt"


def load_model(ckpt_path: Path, device: str = "cpu"):
    t0 = time.perf_counter()
    ck = torch.load(ckpt_path, map_location=device, weights_only=False)
    model = build_model(
        preset=ck["preset"],
        vocab_size=ck["vocab_size"],
        block_size=ck.get("block_size"),
    ).to(device)
    # Cast bf16 weights to fp32 on CPU for standard CPU matmuls
    state = {
        k: (v.float() if (device == "cpu" and v.is_floating_point()) else v)
        for k, v in ck["model_state_dict"].items()
    }
    model.load_state_dict(state)
    model.eval()
    load_ms = (time.perf_counter() - t0) * 1000
    return model, ck, load_ms


@torch.no_grad()
def stream_generate(
    model,
    tok: LinuxTokenizer,
    prompt: str,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_k: int | None = 50,
    top_p: float = 0.9,
    rep_penalty: float = 1.15,
    stream: bool = True,
    device: str = "cpu",
) -> tuple[str, dict]:
    ids = tok.encode(prompt)
    if not ids:
        ids = [tok.eos_id]
    if len(ids) > model.cfg.block_size - 1:
        ids = ids[-(model.cfg.block_size - 1) :]
    idx = torch.tensor([ids], dtype=torch.long, device=device)

    # Phase 1: Prefill full prompt & initialize KV cache
    t_prefill0 = time.perf_counter()
    logits, _, kv_cache = model(idx)
    prefill_ms = (time.perf_counter() - t_prefill0) * 1000

    gen_ids: list[int] = []
    printed_len = 0
    t_dec0 = time.perf_counter()

    # Phase 2: Autoregressive 1-token decode loop using KV cache
    for _ in range(max_new_tokens):
        if len(ids) + len(gen_ids) >= model.cfg.block_size:
            break
        next_logits = logits[:, -1, :].clone()

        if rep_penalty > 1.0 and gen_ids:
            for tid in set(gen_ids[-48:]):
                score = next_logits[0, tid]
                next_logits[0, tid] = score / rep_penalty if score > 0 else score * rep_penalty

        if temperature <= 0.0:
            next_id = torch.argmax(next_logits, dim=-1, keepdim=True)
        else:
            next_logits = next_logits / temperature
            if top_k is not None and top_k > 0:
                v, _ = torch.topk(next_logits, min(top_k, next_logits.size(-1)))
                next_logits[next_logits < v[:, [-1]]] = float("-inf")
            if 0.0 < top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(next_logits, descending=True)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                to_remove = remove_mask.scatter(1, sorted_indices, remove_mask)
                next_logits[to_remove] = float("-inf")
            probs = F.softmax(next_logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)

        tid = int(next_id.item())
        if tid == tok.eos_id:
            break
        gen_ids.append(tid)

        if stream:
            full_text = tok.decode(gen_ids, skip_special_tokens=True)
            delta = full_text[printed_len:]
            if delta:
                sys.stdout.write(delta)
                sys.stdout.flush()
                printed_len = len(full_text)

        logits, _, kv_cache = model(next_id, kv_cache=kv_cache)

    decode_s = max(time.perf_counter() - t_dec0, 1e-6)
    final_text = tok.decode(gen_ids, skip_special_tokens=True)
    if stream:
        sys.stdout.write("\n")
        sys.stdout.flush()

    stats = {
        "prefill_ms": prefill_ms,
        "decode_ms": decode_s * 1000,
        "total_ms": prefill_ms + decode_s * 1000,
        "tokens": len(gen_ids),
        "tok_per_s": len(gen_ids) / decode_s if gen_ids else 0.0,
        "kv_kb": model.kv_cache_bytes(dtype_bytes=2) / 1024.0,
    }
    return final_text, stats


def run_repl(model, tok: LinuxTokenizer, args, device: str):
    print(f"LinuxGPT-2 Base REPL ({args.checkpoint.parent.name}, device={device})")
    print("Type any Linux text/command prefix to continue it. Type 'exit' or Ctrl-D to quit.\n")
    while True:
        try:
            prompt = input("prompt> ")
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt.strip():
            continue
        if prompt.strip().lower() in ("exit", "quit"):
            break
        sys.stdout.write(prompt)
        sys.stdout.flush()
        _, stats = stream_generate(
            model,
            tok,
            prompt,
            max_new_tokens=args.max_tokens,
            temperature=args.temp,
            top_k=args.top_k,
            top_p=args.top_p,
            rep_penalty=args.rep_penalty,
            stream=True,
            device=device,
        )
        print(
            f"  [{stats['total_ms']:.0f} ms | {stats['tokens']} toks | "
            f"{stats['tok_per_s']:.1f} tok/s]\n"
        )


def main():
    parser = argparse.ArgumentParser(description="Base GPT-2 KV-cached inference")
    parser.add_argument("prompt", nargs="?", default=None, help="Raw text/command prefix to continue")
    parser.add_argument("-c", "--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--repl", action="store_true", help="Interactive warm REPL")
    parser.add_argument("--max-tokens", type=int, default=80)
    parser.add_argument("--temp", type=float, default=0.7, help="0.0 for greedy decoding")
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--rep-penalty", type=float, default=1.15)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--stats", action="store_true", help="Print latency and throughput stats")
    args = parser.parse_args()

    if args.seed is not None:
        torch.manual_seed(args.seed)

    if not args.checkpoint.exists():
        print(f"Checkpoint not found: {args.checkpoint}", file=sys.stderr)
        sys.exit(1)

    tok = LinuxTokenizer(args.tokenizer)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, ck, load_ms = load_model(args.checkpoint, device=device)

    if args.repl:
        print(f"Loaded gpt2 ({ck['preset']}) in {load_ms:.0f} ms.")
        run_repl(model, tok, args, device)
        return

    if args.prompt is None:
        parser.print_help()
        sys.exit(1)

    sys.stdout.write(args.prompt)
    sys.stdout.flush()
    _, stats = stream_generate(
        model,
        tok,
        args.prompt,
        max_new_tokens=args.max_tokens,
        temperature=args.temp,
        top_k=args.top_k,
        top_p=args.top_p,
        rep_penalty=args.rep_penalty,
        stream=True,
        device=device,
    )
    if args.stats:
        print(
            f"\n[gpt2-{ck['preset']} | load={load_ms:.0f}ms | prefill={stats['prefill_ms']:.0f}ms | "
            f"decode={stats['decode_ms']:.0f}ms ({stats['tok_per_s']:.1f} tok/s)]"
        )


if __name__ == "__main__":
    main()
