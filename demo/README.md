# Live serving demo

A browser demo around the phase 4 engine. It loads GPT-2 once, drives the real
`LLMEngine` (FCFS continuous-batching scheduler + paged KV cache), streams tokens
to the page over SSE, and shows a HUD of numbers measured inside that process.

Nothing here reimplements generation: `demo/` is a transport + measurement layer
on top of `scheduler_continuous_batching/engine.py`.

## Run

From the repository root, after `pip install -r requirements.txt`:

```bash
uvicorn demo.serve:app --host 127.0.0.1 --port 8000
```

Open <http://127.0.0.1:8000>. The first start downloads GPT-2 (~500 MB) into the
Hugging Face cache; after that startup is a couple of seconds.

Stopping: an open page keeps one SSE connection alive, and uvicorn's graceful
shutdown waits for connections, so close the tab (or press Ctrl-C twice) when
you want the server to exit immediately.

Device selection is automatic: CUDA when `torch.cuda.is_available()`, otherwise
CPU. Force or constrain it with environment variables:

| Variable | Default | Meaning |
| --- | --- | --- |
| `DEMO_DEVICE` | auto (`cuda` if available) | `cpu` or `cuda` |
| `DEMO_NUM_BLOCKS` | `256` | size of the paged KV pool (256 × 16 tokens = 4096 token slots) |
| `DEMO_BLOCK_SIZE` | `16` | tokens per KV block |
| `DEMO_MAX_BATCH` | `8` | scheduler admission limit per step |

On CPU everything works, but a step is tens of milliseconds instead of single
digits, so a burst of 8 takes noticeably longer to drain; the HUD numbers will
show that honestly.

## What the page shows

- **Prompt box + streamed output.** Tokens appear as the engine produces them
  (one SSE event per generated token, tagged with the request id).
- **HUD.** Tokens/s (2 s sliding window), TTFT p50/last, ITL p50/p95, decode
  batch size, run-queue depth / running count, last step time, tokens generated,
  and paged-KV blocks in use out of the pool.
- **“Fire N concurrent”.** Queues N requests into the same engine at once. The
  decode batch size, queue depth and aggregate throughput visibly rise while each
  request keeps streaming into its own lane.

## Concurrency model

One `LLMEngine`, one engine step loop, many in-flight requests.

`demo/runtime.py` runs an asyncio task whose only job is:

```python
await asyncio.to_thread(engine.step)   # blocking forward pass, off the event loop
stats = engine.last_step_stats         # what the engine just did
publish(token / request_done / metrics events)
```

- `engine.step()` is synchronous. It runs in a worker thread so the event loop
  keeps serving HTTP (and SSE) while the forward pass computes; PyTorch releases
  the GIL for its kernels.
- Every HTTP request is tokenized and handed to the same `Scheduler` through
  `engine.add_request`. The scheduler decides each step who prefills and who
  decodes; `engine._batched_decode` runs all decode requests in one forward pass.
  There is no per-request generator and no second engine, so the batching the HUD
  reports is the batching that actually happened.
- Requests are submitted from the event loop while a step may be running in the
  worker thread. `add_request` only appends to the scheduler's FCFS wait list,
  and CPython list operations are atomic, so submissions never tear state; a
  request simply joins the next scheduling decision.

## Where the numbers come from

Engine-sourced (read from `StepStats`, which `LLMEngine.step()` now records in
`engine.last_step_stats`):

| HUD field | Source |
| --- | --- |
| decode batch size | number of sequences in the batched decode pass for that step |
| run queue / running | `len(scheduler.waiting)` / `len(scheduler.running)` |
| KV blocks used / total | `scheduler.num_blocks - scheduler.num_free_blocks`, `scheduler.num_blocks` |
| step time | `perf_counter` around the whole `step()` call |
| tokens generated | sum of tokens appended by the engine |
| per-token events | `StepStats.new_tokens` (exact token ids the step produced) |

Measured in the server from timestamps around those steps:

| HUD field | Source |
| --- | --- |
| TTFT | `perf_counter` at submission → `perf_counter` when the first token's step returns |
| ITL p50/p95 | gaps between consecutive token steps per request (all requests, last 500 samples) |
| tokens/s | generated tokens in a 2 s sliding window ÷ 2 s |
| request latency | submission → finish event |

Added hook, and why: the engine previously returned only the list of finished
requests, so a server could see *that* a request finished but not which requests
advanced, which tokens were produced, or how much of the KV pool was in use.
`StepStats` is that minimal, documented addition (~30 lines in
`scheduler_continuous_batching/engine.py`). It does not change scheduling or
generation behaviour; `run_to_completion()` and `benchmark()` still work as
before.

Omitted: nothing on the page is estimated or hardcoded. There is no synthetic
"GPU util" or "queue latency" number, because the engine cannot measure those
without adding CUDA event timers / a preemption path — so they are not shown.

## HTTP surface

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/` | the page |
| `GET` | `/api/health` | device, model, batch limit, block geometry |
| `POST` | `/api/requests` | `{"prompt": str, "max_new_tokens": int}` → `{"id": int}` |
| `POST` | `/api/burst` | `{"n": 1..32, "max_new_tokens": int}` → queue N requests |
| `GET` | `/api/events` | multiplexed SSE: `request_started`, `token`, `request_done`, `metrics` |
| `GET` | `/api/stream?prompt=…&max_new_tokens=…` | single-request SSE (curl-friendly) |
| `GET` | `/api/metrics` | latest metrics snapshot as JSON |

Why SSE and why multiplexed: token delivery only needs server → client, which is
exactly SSE, and it works through plain `StreamingResponse` with no extra
dependency. Browsers cap HTTP/1.1 connections per origin at about six, so eight
independent `EventSource` streams would stall precisely when the burst button is
pressed. `/api/events` is a single connection carrying every request's events
plus the metrics snapshot; `/api/stream` is a filtered view of the same bus for
scripted checks.

```bash
curl -N "http://127.0.0.1:8000/api/stream?prompt=The%20capital%20of%20France%20is&max_new_tokens=16"
curl -s -X POST localhost:8000/api/burst -H 'content-type: application/json' -d '{"n": 8, "max_new_tokens": 40}'
```

## Tests

The demo has CPU-only tests that need no weights and no network:

```bash
python -m pytest tests/test_demo_metrics.py tests/test_demo_runtime.py tests/test_demo_server.py
```

- `tests/test_demo_metrics.py` — percentiles, the throughput window, the
  incremental-token text buffer (including split UTF-8), TTFT/ITL bookkeeping.
- `tests/test_demo_runtime.py` — a fake engine reusing the real `Scheduler` and
  real `StepStats`; asserts a burst actually raises `batch_size` above 1, that
  the queue depth appears, that every request streams exactly
  `max_new_tokens` tokens, and that EOS ends a request.
- `tests/test_demo_server.py` — HTTP surface and SSE wiring through the injected
  fake backend (no GPT-2 download).

`pytest` and `httpx` are not runtime dependencies; install them separately for
the test run (`pip install pytest httpx`).

## Screenshot

`docs/demo.png` is a full-page headless-Chrome screenshot of the app running
locally on the RTX 4080 Laptop, captured with the page mid-burst:

1. `uvicorn demo.serve:app --port 8123` (CUDA device selected automatically).
2. Load the page, set max new tokens to 200 and burst size to 32.
3. Click “Generate (streamed)”, then “Fire 32 concurrent”.
4. Full-page (`body`) screenshot while requests were still in flight.

At capture time the DOM reported: `batch_size 8`, `run queue 24 / running 8`,
`KV 95 / 256 blocks (37.1%)`, `384 tokens/s`, 32 lane cards, 0 finished. Those
numbers are whatever the engine produced for that run — the screenshot is not
staged or edited.

No `.webm`/gif is shipped: this environment has no screen recording, so a
headless screenshot is the artifact that can actually be produced and verified
here. The animation worth recording is the burst button; run the app locally to
see it.
