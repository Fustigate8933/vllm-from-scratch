"""Bridges the synchronous continuous-batching engine to async HTTP clients.

Concurrency model
-----------------
There is exactly one `LLMEngine` instance and exactly one engine step loop. The
loop is an asyncio task that calls the blocking `engine.step()` in a worker
thread (`asyncio.to_thread`) so the event loop keeps serving HTTP while the
forward pass runs. Every request submitted over HTTP goes into the same FCFS
scheduler, so concurrent requests are batched by the engine itself — there is no
per-request generator and no second engine.

Each step returns `StepStats` (recorded inside `LLMEngine.step`). The loop turns
those into events (`token`, `request_done`, `metrics`) and fans them out to SSE
subscribers. All metric numbers come from that stats object or from timestamps
taken around the step call; none are estimated.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field

from demo.metrics import IncrementalText, MetricsCollector

GPT2_EOS_TOKEN_ID = 50256
MAX_MODEL_TOKENS = 1024

# Prompts for the "fire N concurrent requests" button. Short on purpose: the
# demo should show batching, not spend its time on CPU prefill.
BURST_PROMPTS = [
    "The future of computing is",
    "In a distant galaxy there was",
    "The best way to learn is",
    "Scientists announced today that",
    "Once upon a time there was a",
    "The secret to good coffee is",
    "A robot walked into a bar and",
    "The ocean is full of",
]


class EventBus:
    """Fan-out of JSON events to zero or more async subscribers."""

    def __init__(self, max_queue: int = 4096):
        self._subscribers: set[asyncio.Queue] = set()
        self._max_queue = max_queue

    def subscribe(self) -> asyncio.Queue:
        queue: asyncio.Queue = asyncio.Queue(maxsize=self._max_queue)
        self._subscribers.add(queue)
        return queue

    def unsubscribe(self, queue: asyncio.Queue) -> None:
        self._subscribers.discard(queue)

    def publish(self, event: dict) -> None:
        for queue in list(self._subscribers):
            if queue.full():
                # Slow client: drop the oldest event rather than block the
                # engine loop. Metrics events refresh every 100 ms, so the HUD
                # recovers immediately; a dropped token is visible as a gap.
                try:
                    queue.get_nowait()
                except asyncio.QueueEmpty:  # pragma: no cover - defensive
                    pass
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:  # pragma: no cover - defensive
                pass


@dataclass
class RequestState:
    request_id: int
    prompt: str
    prompt_tokens: list[int]
    max_new_tokens: int
    submitted_at: float
    text: IncrementalText
    first_token_at: float | None = None
    last_token_at: float | None = None
    tokens_generated: int = 0
    finished: bool = False


@dataclass
class Submission:
    request_id: int
    prompt: str
    prompt_tokens: int
    max_new_tokens: int
    notes: list[str] = field(default_factory=list)


class Runtime:
    IDLE_SLEEP_S = 0.003
    METRICS_INTERVAL_S = 0.1

    def __init__(
        self,
        engine,
        tokenizer,
        *,
        device: str = "cpu",
        model_name: str = "gpt2",
        metrics_interval_s: float | None = None,
    ):
        self.engine = engine
        self.tokenizer = tokenizer
        self.device = device
        self.model_name = model_name
        self.bus = EventBus()
        self.metrics = MetricsCollector()
        # Seed the KV geometry from the engine so the HUD is correct before the
        # first step (and after an idle period).
        self.metrics.total_blocks = engine.scheduler.num_blocks
        self.metrics.free_blocks = engine.scheduler.num_free_blocks
        self.requests: dict[int, RequestState] = {}
        if metrics_interval_s is not None:
            self.METRICS_INTERVAL_S = metrics_interval_s

        self._loop_task: asyncio.Task | None = None
        self._stopping = False
        self._last_metrics_publish = 0.0
        self._max_prompt_tokens = min(
            int(getattr(tokenizer, "model_max_length", MAX_MODEL_TOKENS) or MAX_MODEL_TOKENS),
            MAX_MODEL_TOKENS,
        )

    # -- lifecycle ---------------------------------------------------------
    async def start(self) -> None:
        if self._loop_task is not None:
            return
        self._stopping = False
        self._loop_task = asyncio.create_task(self._engine_loop(), name="engine-loop")

    async def stop(self) -> None:
        self._stopping = True
        task = self._loop_task
        self._loop_task = None
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass

    # -- submission --------------------------------------------------------
    def submit(self, prompt: str, max_new_tokens: int = 48) -> Submission:
        """Tokenize, register with the shared engine, return the request id."""
        cleaned = prompt.strip()
        if not cleaned:
            raise ValueError("prompt must not be empty")

        notes: list[str] = []
        ids = self.tokenizer.encode(cleaned)
        if len(ids) > self._max_prompt_tokens:
            ids = ids[: self._max_prompt_tokens]
            notes.append(f"prompt truncated to {self._max_prompt_tokens} tokens")

        room = MAX_MODEL_TOKENS - len(ids)
        wanted = max(1, int(max_new_tokens))
        if wanted > room:
            wanted = max(1, room)
            notes.append(f"max_new_tokens clamped to {wanted} (context limit)")

        request_id = self.engine.add_request(ids, max_new_tokens=wanted)
        state = RequestState(
            request_id=request_id,
            prompt=cleaned,
            prompt_tokens=ids,
            max_new_tokens=wanted,
            submitted_at=time.perf_counter(),
            text=IncrementalText(self.tokenizer, ids),
        )
        self.requests[request_id] = state
        self.metrics.request_submitted()

        submission = Submission(
            request_id=request_id,
            prompt=cleaned,
            prompt_tokens=len(ids),
            max_new_tokens=wanted,
            notes=notes,
        )
        self.bus.publish(
            {
                "type": "request_started",
                "id": request_id,
                "prompt": cleaned,
                "max_new_tokens": wanted,
                "prompt_tokens": len(ids),
                "note": "; ".join(notes) or None,
                "at": time.perf_counter(),
            }
        )
        self._publish_metrics(force=True)
        return submission

    def submit_burst(self, n: int, max_new_tokens: int = 48) -> list[Submission]:
        """Queue `n` requests at once so the scheduler has to batch them."""
        return [
            self.submit(BURST_PROMPTS[i % len(BURST_PROMPTS)], max_new_tokens)
            for i in range(n)
        ]

    # -- engine loop -------------------------------------------------------
    async def _engine_loop(self) -> None:
        while not self._stopping:
            if not self.engine.scheduler.has_pending_work:
                self.metrics.note_idle()
                self._publish_metrics()
                await asyncio.sleep(self.IDLE_SLEEP_S)
                continue

            # Blocking forward pass off the event loop; torch releases the GIL
            # for its kernels, so HTTP traffic stays responsive.
            await asyncio.to_thread(self.engine.step)
            stats = self.engine.last_step_stats
            now = time.perf_counter()
            if stats is not None:
                self._handle_step(stats, now)
            await asyncio.sleep(0)

    def _handle_step(self, stats, now: float) -> None:
        self.metrics.record_step(stats, now)

        finished_by_engine = set(stats.finished_request_ids)
        finished_any = False
        for request_id, token_ids in stats.new_tokens.items():
            state = self.requests.get(request_id)
            if state is None:
                continue

            if state.first_token_at is None:
                state.first_token_at = now
                self.metrics.record_ttft(now - state.submitted_at)
            state.last_token_at = now
            state.tokens_generated += len(token_ids)
            self.metrics.record_token(request_id, now, len(token_ids))

            chunk = state.text.push(token_ids)
            if chunk:
                self.bus.publish(
                    {
                        "type": "token",
                        "id": request_id,
                        "text": chunk,
                        "tokens": state.tokens_generated,
                        "at": now,
                    }
                )

            hit_eos = token_ids and token_ids[-1] == GPT2_EOS_TOKEN_ID
            if hit_eos or state.tokens_generated >= state.max_new_tokens:
                self._finish(state, now, "eos" if hit_eos else "max_new_tokens")
                finished_any = True

        for request_id in finished_by_engine:
            state = self.requests.get(request_id)
            if state is not None and not state.finished:
                self._finish(state, now, "finished")
                finished_any = True

        # Always publish the snapshot for the step that finished a request, so
        # the HUD's final numbers are not stuck behind the 100 ms throttle.
        self._publish_metrics(force=finished_any)

    def _finish(self, state: RequestState, now: float, reason: str) -> None:
        if state.finished:
            return
        state.finished = True
        tail = state.text.flush()
        if tail:
            self.bus.publish(
                {"type": "token", "id": state.request_id, "text": tail, "tokens": state.tokens_generated, "at": now}
            )
        ttft_ms = None if state.first_token_at is None else round((state.first_token_at - state.submitted_at) * 1000.0, 2)
        elapsed = now - state.submitted_at
        self.metrics.request_finished(state.request_id)
        self.bus.publish(
            {
                "type": "request_done",
                "id": state.request_id,
                "reason": reason,
                "tokens": state.tokens_generated,
                "ttft_ms": ttft_ms,
                "elapsed_ms": round(elapsed * 1000.0, 2),
                "at": now,
            }
        )
        # Keep the state around for late-joining debug reads, but drop it from
        # the hot path so a long-running server does not grow without bound.
        del self.requests[state.request_id]

    # -- metrics -----------------------------------------------------------
    def _publish_metrics(self, force: bool = False) -> None:
        now = time.perf_counter()
        if not force and now - self._last_metrics_publish < self.METRICS_INTERVAL_S:
            return
        self._last_metrics_publish = now
        snapshot = self.metrics.snapshot(now)
        snapshot["type"] = "metrics"
        snapshot["at"] = now
        self.bus.publish(snapshot)

    def metrics_snapshot(self) -> dict:
        snapshot = self.metrics.snapshot(time.perf_counter())
        snapshot["type"] = "metrics"
        return snapshot

    def health(self) -> dict:
        return {
            "status": "ok",
            "device": self.device,
            "model": self.model_name,
            "max_batch_size": self.engine.scheduler.max_batch_size,
            "block_size": self.engine.scheduler.block_size,
            "num_blocks": self.engine.scheduler.num_blocks,
            "max_model_tokens": MAX_MODEL_TOKENS,
            "active_requests": self.metrics.active_requests,
            "requests_total": self.metrics.requests_total,
            "tokens_total": self.metrics.tokens_total,
        }
