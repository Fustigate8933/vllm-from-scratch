"""
Benchmark runner: compares all implemented phases side-by-side.
Saves results to benchmarks/results.json for tracking progress.
"""

import json
import time
import os
import torch
from pathlib import Path
from transformers import GPT2Tokenizer
from models.gpt2_loader import load_gpt2_weights

RESULTS_FILE = Path(__file__).parent / "results.json"


def load_previous_results() -> list[dict]:
    if RESULTS_FILE.exists():
        return json.loads(RESULTS_FILE.read_text())
    return []


def save_result(result: dict):
    results = load_previous_results()
    results.append(result)
    RESULTS_FILE.write_text(json.dumps(results, indent=2))


def get_gpu_memory() -> dict:
    """Snapshot GPU memory usage."""
    if not torch.cuda.is_available():
        return {}
    return {
        "allocated_mb": round(torch.cuda.memory_allocated() / 1024**2, 1),
        "reserved_mb": round(torch.cuda.memory_reserved() / 1024**2, 1),
        "peak_mb": round(torch.cuda.max_memory_allocated() / 1024**2, 1),
    }


def bench_phase(phase_name: str, generate_fn, tokens: torch.Tensor, weights: dict, max_new_tokens: int) -> dict:
    """Run a phase's generate function and collect metrics."""
    # Warmup
    generate_fn(tokens, weights, max_new_tokens=5)
    torch.cuda.synchronize() if torch.cuda.is_available() else None

    # Reset peak tracking
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    mem_before = get_gpu_memory()

    # Timed run
    start = time.perf_counter()
    output_ids = generate_fn(tokens, weights, max_new_tokens=max_new_tokens)
    torch.cuda.synchronize() if torch.cuda.is_available() else None
    elapsed = time.perf_counter() - start

    mem_after = get_gpu_memory()

    n_generated = len(output_ids) - tokens.shape[1]
    tok_per_sec = n_generated / elapsed

    return {
        "phase": phase_name,
        "max_new_tokens": max_new_tokens,
        "tokens_generated": n_generated,
        "elapsed_s": round(elapsed, 4),
        "tok_per_sec": round(tok_per_sec, 1),
        "prompt_len": tokens.shape[1],
        "memory": {
            "before_mb": mem_before.get("allocated_mb", 0),
            "after_mb": mem_after.get("allocated_mb", 0),
            "peak_mb": mem_after.get("peak_mb", 0),
            "delta_mb": round(mem_after.get("allocated_mb", 0) - mem_before.get("allocated_mb", 0), 1),
        },
        "output_preview": None,  # filled below
    }


def run_all(max_new_tokens: int = 100):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    print(f"Generating {max_new_tokens} tokens per phase\n")

    weights = load_gpt2_weights(device=device)
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    prompt = "The meaning of life is"
    tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)

    phases = []

    # Phase 1: Naive
    try:
        from naive.generate import generate as gen1
        r = bench_phase("naive", gen1, tokens, weights, max_new_tokens)
        r["output_preview"] = tokenizer.decode(gen1(tokens, weights, max_new_tokens=20))[:80]
        phases.append(r)
        print(f"  Phase 1 (naive):  {r['tok_per_sec']:>7.1f} tok/s  ({r['elapsed_s']:.3f}s)  peak: {r['memory']['peak_mb']:.0f}MB  delta: {r['memory']['delta_mb']:.1f}MB")
    except Exception as e:
        print(f"  Phase 1: SKIP ({e})")

    # Phase 2: KV Cache
    try:
        from kvcache.generate import generate as gen2
        r = bench_phase("kvcache", gen2, tokens, weights, max_new_tokens)
        r["output_preview"] = tokenizer.decode(gen2(tokens, weights, max_new_tokens=20))[:80]
        phases.append(r)
        print(f"  Phase 2 (kvcache): {r['tok_per_sec']:>7.1f} tok/s  ({r['elapsed_s']:.3f}s)  peak: {r['memory']['peak_mb']:.0f}MB  delta: {r['memory']['delta_mb']:.1f}MB")
    except Exception as e:
        print(f"  Phase 2: SKIP ({e})")

    # Phase 3: Paged
    try:
        from kvcache_paged.generate import generate as gen3
        r = bench_phase("kvcache_paged", gen3, tokens, weights, max_new_tokens)
        r["output_preview"] = tokenizer.decode(gen3(tokens, weights, max_new_tokens=20))[:80]
        phases.append(r)
        print(f"  Phase 3 (paged):  {r['tok_per_sec']:>7.1f} tok/s  ({r['elapsed_s']:.3f}s)  peak: {r['memory']['peak_mb']:.0f}MB  delta: {r['memory']['delta_mb']:.1f}MB")
    except Exception as e:
        print(f"  Phase 3: SKIP ({e})")

    # Phase 4: Scheduler (will measure throughput differently)
    try:
        from scheduler_continuous_batching.engine import benchmark as bench4
        r = bench4(weights, tokenizer, device)
        phases.append(r)
        print(f"  Phase 4 (sched):  {r['tok_per_sec']:>7.1f} tok/s  ({r.get('requests_per_sec', '?')} req/s)")
    except Exception as e:
        print(f"  Phase 4: SKIP ({e})")

    # Phase 5: Triton PagedAttention
    try:
        from phase5_optimized.engine import benchmark as bench5
        r = bench5(weights, tokenizer, device)
        phases.append(r)
        print(f"  Phase 5 (triton): {r['tok_per_sec']:>7.1f} tok/s  ({r.get('requests_per_sec', '?')} req/s)")
    except Exception as e:
        print(f"  Phase 5: SKIP ({e})")

    # Save
    run = {
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "device": device,
        "prompt": prompt,
        "max_new_tokens": max_new_tokens,
        "phases": phases,
    }

    if torch.cuda.is_available():
        run["gpu"] = torch.cuda.get_device_name()

    save_result(run)
    print(f"\nResults saved to {RESULTS_FILE}")
    print(f"Total runs recorded: {len(load_previous_results())}")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=100, help="Max new tokens to generate")
    args = parser.parse_args()
    run_all(max_new_tokens=args.tokens)
