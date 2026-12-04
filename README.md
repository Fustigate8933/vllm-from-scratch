# vLLM From Scratch

Reimplementation of vLLM's core LLM serving engine, built up in five phases on
top of a hand-written GPT-2 forward pass (no `model.generate()`, no attention
library — just PyTorch, and Triton for the last phase).

## What each phase demonstrates

| Phase | Directory | Demonstrates |
| --- | --- | --- |
| 1 | `naive/` | Autoregressive decoding with a full forward pass per token: no cache, O(n²) work. |
| 2 | `kvcache/` | Prefill/decode split with a per-layer K/V cache, so each new token costs one token of compute. |
| 3 | `kvcache_paged/` | PagedAttention-style storage: one global block pool plus per-request block tables instead of contiguous per-request KV tensors. |
| 4 | `scheduler_continuous_batching/` | Continuous batching: a scheduler decides each iteration which requests prefill and which decode, and decode runs as one batched forward pass. |
| 5 | `phase5_optimized/` | The phase 4 engine with the per-request KV gather and attention replaced by a fused Triton kernel. |

## Requirements

Verified with Python 3.12.3, torch 2.12.1+cu130, transformers 5.12.1,
triton 3.7.1, numpy 2.5.0 on an NVIDIA RTX 4080 Laptop GPU (11.6 GiB,
driver 610.57.04). Everything also runs on CPU — slower, and the Triton kernel
still requires CUDA at runtime.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

`pip install -e .` makes the phase packages importable when you run a script by
path. Without it, run the phases as modules from the repository root
(`python -m naive.generate`), which puts the repository root on `sys.path`.

The first run downloads GPT-2 (124M parameters, ~500 MB) into the Hugging Face
cache. After that the cache is reused; set `HF_HUB_OFFLINE=1` to prove a run
needs no network.

## Run a phase

From the repository root:

```bash
python -m naive.generate                         # phase 1: naive, no cache
python -m kvcache.generate                       # phase 2: KV cache
python -m kvcache_paged.generate                 # phase 3: paged KV cache
python -m scheduler_continuous_batching.generate  # phase 4: continuous batching
python -m benchmarks.run_all --tokens 20         # phases 1-5 side by side
```

Each phase's `__main__` block loads GPT-2, generates 50 tokens (40 for phase 4)
from a fixed prompt, and prints throughput for that run. Phase 4 also prints a
sequential no-batching comparison measured in the same process.

To run on CPU, hide the GPU:

```bash
CUDA_VISIBLE_DEVICES="" python -m kvcache_paged.generate
```

Phase 5 has no `__main__` block; it is measured through `benchmarks.run_all`.

## Live demo

A browser demo drives the phase 4 engine directly: GPT-2 is loaded once, every
prompt goes through the same continuous-batching scheduler, tokens stream to the
page as they are produced, and a HUD shows engine-measured numbers (decode batch
size, run-queue depth, paged-KV blocks in use, tokens/s, TTFT, inter-token
latency). A "fire N concurrent" button queues several requests at once so the
batch occupancy and aggregate throughput visibly rise.

```bash
uvicorn demo.serve:app --host 127.0.0.1 --port 8000
# then open http://127.0.0.1:8000
```

Runs on CUDA when available and on CPU otherwise. See `demo/README.md` for the
concurrency model, the endpoint list, and exactly where each HUD number comes
from.

![Live demo: 32 concurrent requests, decode batch size 8, 37% of the paged KV
pool in use](docs/demo.png)

## Benchmarks

```bash
python -m benchmarks.run_all --tokens 100
```

Appends one run to `benchmarks/results.json`. See `benchmarks/README.md` for how
the harness works, what the JSON fields mean, and why the numbers in the file
should be treated as provisional.

## Tests

`tests/test_scheduler_blocks.py` is CPU-only and needs no weights or network:

```bash
python tests/test_scheduler_blocks.py     # or: python -m pytest tests/
```

`tests/test_phase1.py` compares the phase 1 forward pass against HuggingFace. It
downloads GPT-2 and needs both models in memory, so it is skipped unless you opt
in with `RUN_DOWNLOAD_TESTS=1`.

The demo has its own CPU-only tests (fake engine, no weights, no network):
`tests/test_demo_metrics.py`, `tests/test_demo_runtime.py`,
`tests/test_demo_server.py`.

`pytest` and `httpx` are not runtime dependencies; install them separately for
the test run (`pip install pytest httpx`).

## Layout

```
models/gpt2_loader.py                  GPT-2 weights -> flat dict of tensors
naive/generate.py                      phase 1
kvcache/generate.py                    phase 2
kvcache_paged/generate.py              phase 3 (block pool, block table)
scheduler_continuous_batching/         phase 4 (request, scheduler, engine)
phase5_optimized/                      phase 5 (Triton kernel + engine)
benchmarks/run_all.py                  phase comparison harness
demo/                                  live streaming server + HUD page
tests/                                 CPU unit test + download-gated parity test
```
