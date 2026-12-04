# Benchmark notes

`run_all.py` runs every phase on the same prompt and appends one run to
`results.json`. It has no statistics, no repetition, and no pinned clocks: it is
a development harness for spotting regressions, not a benchmark suite.

```bash
python -m benchmarks.run_all                 # 100 new tokens per phase (default)
python -m benchmarks.run_all --tokens 20     # shorter run
```

The only flag is `--tokens` (default 100).

## How a run works

- `load_gpt2_weights()` loads GPT-2 once; every phase reuses that weights dict.
- Phases 1-3 (`naive`, `kvcache`, `kvcache_paged`) are timed on a single
  request: one warmup call of 5 tokens, then a timed call of `--tokens` tokens.
- Phases 4 and 5 are not timed by that helper. Their `benchmark()` helpers
  enqueue 8 fixed prompts with `max_new_tokens=50` each and time the whole
  `run_to_completion()` loop. So their `tok_per_sec` is measured over a batch of
  8 concurrent requests, not one, and is not directly comparable with phases
  1-3.
- Before the timed run the harness calls `torch.cuda.reset_peak_memory_stats()`
  and records allocated/reserved/peak memory; on CPU those fields are zero.
- Any phase that raises is caught, printed as `SKIP`, and omitted from
  `phases`, so a run can legitimately have fewer than five entries.

## Fields

Run entry:

| Field | Meaning |
| --- | --- |
| `timestamp` | Local time the run finished (`%Y-%m-%d %H:%M:%S`). |
| `device` | `cuda` or `cpu`, from `torch.cuda.is_available()`. |
| `gpu` | `torch.cuda.get_device_name()`, present only on CUDA runs. |
| `prompt` | The one prompt used by phases 1-3 (`"The meaning of life is"`). |
| `max_new_tokens` | The `--tokens` value for phases 1-3. Phases 4-5 always use 50. |
| `phases` | One entry per phase that ran, in phase order. |

Phase entry (phases 1-3):

| Field | Meaning |
| --- | --- |
| `phase` | `naive`, `kvcache`, `kvcache_paged` (`phase1_naive`, `phase2_kvcache`, `phase3_paged` in early runs). |
| `max_new_tokens` | Tokens requested for the timed run. |
| `tokens_generated` | `len(output_ids) - prompt_len`, i.e. generated tokens including the first one. |
| `elapsed_s` | Wall time of the timed run only, warmup excluded. |
| `tok_per_sec` | `tokens_generated / elapsed_s` for that single stream. |
| `prompt_len` | Prompt length in tokens. |
| `memory.before_mb` / `after_mb` | Allocated GPU MB before and after the timed run. |
| `memory.peak_mb` | Peak allocated GPU MB during the timed run. |
| `memory.delta_mb` | `after_mb - before_mb`. |
| `output_preview` | First 80 characters of a separate 20-token generation. |

Phase entry (phases 4-5):

| Field | Meaning |
| --- | --- |
| `phase` | `phase4_scheduler` or `phase5_triton`. |
| `num_requests` | Requests submitted (8). |
| `total_output_tokens` | Sum of generated tokens across all requests. |
| `elapsed_s` / `tok_per_sec` | Wall time of `run_to_completion()` and throughput over that batch. |
| `requests_per_sec` | `num_requests / elapsed_s`. |

Phases 4-5 have no `tokens_generated`, `memory`, or `output_preview`; the phase
4/5 helpers are engine-level throughput measurements, not per-request ones.

## Hardware and scope

All recorded runs come from one machine: NVIDIA GeForce RTX 4080 Laptop GPU
(11.6 GiB), Python 3.12.3, torch 2.12.1+cu130, transformers 5.12.1, triton
3.7.1. Laptop power limits and thermals move the numbers; nothing here is
pinned, repeated, or statistically summarised. Treat a single run as a spot
check only.

## Caveats about the data in `results.json`

- It is a historical log, not a result set. The 12 runs were recorded on
  2026-06-27 while the harness itself was being changed, so the schema is not
  uniform:
  - runs 1-3 have no `memory` block (it was added later);
  - runs 1-3 label phases `phase1_naive` / `phase2_kvcache` / `phase3_paged`,
    runs 8-12 use `naive` / `kvcache` / `kvcache_paged`;
  - runs 4-7 recorded `phases: []`: every phase was skipped by the `except`
    handler in that state of the tree, so they contain no measurements at all.
- Variance is large even between otherwise identical runs: `naive` ranges from
  13.6 to 367.0 tok/s and `kvcache` from 231.4 to 514.3 tok/s. The 13.6 tok/s
  entry is a 500-token run; the rest is thermal noise and prompt-length
  differences. Do not compare across runs without checking `max_new_tokens`.
- Phase 5 (Triton) is **slower** than phase 4 (PyTorch batched decode) in every
  recorded run where both appear: 9.9 / 67.8 / 293.5 tok/s against 704.5 /
  734.3 / 548.3 tok/s. The kernel launches one program per (request, head) and
  gathers KV in `BLOCK_KV`-token chunks, so at 8 requests and ~50 tokens of
  context it does not have enough work to beat the vectorised PyTorch path.
  The numbers are recorded as measured; they are not adjusted.
- There is no comparison against real vLLM in this file.

New runs are appended, never rewritten: `results.json` keeps its history so the
provisional entries above stay auditable.
