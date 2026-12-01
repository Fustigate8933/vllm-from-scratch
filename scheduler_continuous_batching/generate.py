"""
Phase 4 entry point: demonstrate continuous batching.

Simulates multiple requests arriving over time, processed by the engine.
"""

import time
import torch
from transformers import GPT2Tokenizer
from models.gpt2_loader import load_gpt2_weights
from scheduler_continuous_batching.engine import LLMEngine, benchmark


def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")

    print("Loading GPT-2 weights...")
    weights = load_gpt2_weights(device=device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

    # --- Demo: multiple requests processed concurrently ---
    engine = LLMEngine(weights, device=device)

    prompts = [
        "The meaning of life is",
        "Once upon a time",
        "In the beginning there was",
        "The quick brown fox jumped over",
    ]

    print(f"\nSubmitting {len(prompts)} requests for concurrent processing:\n")
    for p in prompts:
        tokens = tokenizer.encode(p)
        req_id = engine.add_request(tokens, max_new_tokens=40)
        print(f"  Request {req_id}: \"{p}\" ({len(tokens)} prompt tokens)")

    print("\nRunning engine...")
    start = time.perf_counter()
    finished = engine.run_to_completion()
    elapsed = time.perf_counter() - start

    print(f"\nCompleted {len(finished)} requests in {elapsed:.3f}s\n")
    total_tokens = 0
    for req in finished:
        output = tokenizer.decode(req.prompt_tokens + req.output_tokens)
        total_tokens += len(req.output_tokens)
        print(f"  [{req.request_id}] ({len(req.output_tokens)} tokens): {output[:100]}...")

    print(f"\n  Total output tokens: {total_tokens}")
    print(f"  Throughput: {total_tokens / elapsed:.1f} tok/s")
    print(f"  Request throughput: {len(finished) / elapsed:.2f} req/s")

    # --- Compare: sequential (no batching) ---
    print("\n--- Comparison: sequential (one at a time) ---")
    from kvcache.generate import generate as gen2

    start = time.perf_counter()
    for p in prompts:
        tokens = tokenizer.encode(p, return_tensors="pt").to(device)
        gen2(tokens, weights, max_new_tokens=40)
    seq_elapsed = time.perf_counter() - start

    print(f"  Sequential: {seq_elapsed:.3f}s for {len(prompts)} requests")
    print(f"  Continuous batching speedup: {seq_elapsed / elapsed:.2f}x")


if __name__ == "__main__":
    main()
