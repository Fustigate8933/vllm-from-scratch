"""Measured metrics for the streaming demo.

Everything in here is measured in-process: token arrival timestamps are taken
when the engine step that produced them returns, KV-block and batch numbers are
copied straight out of `LLMEngine.last_step_stats`, and TTFT is the wall-clock
gap between accepting a request and appending its first generated token.

This module is deliberately pure Python (no torch) so it can be unit-tested
without loading GPT-2.
"""

from __future__ import annotations

from collections import deque


def percentile(sorted_values: list[float], q: float) -> float:
    """Linear-interpolated percentile, same convention as numpy.percentile.

    `sorted_values` must already be sorted. `q` is 0..100.
    """
    if not sorted_values:
        raise ValueError("percentile of empty sequence")
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    rank = (q / 100.0) * (len(sorted_values) - 1)
    low = int(rank)
    high = min(low + 1, len(sorted_values) - 1)
    frac = rank - low
    return float(sorted_values[low] + (sorted_values[high] - sorted_values[low]) * frac)


class RateWindow:
    """Count of events per second over a sliding time window."""

    def __init__(self, window_s: float = 2.0):
        self.window_s = window_s
        self._events: deque[tuple[float, int]] = deque()
        self._count = 0

    def add(self, now: float, n: int = 1) -> None:
        if n <= 0:
            return
        self._events.append((now, n))
        self._count += n

    def _expire(self, now: float) -> None:
        cutoff = now - self.window_s
        while self._events and self._events[0][0] < cutoff:
            _, n = self._events.popleft()
            self._count -= n

    def rate(self, now: float) -> float:
        """Windowed average: tokens seen in the last `window_s` / `window_s`."""
        self._expire(now)
        return self._count / self.window_s


class IncrementalText:
    """Turn a growing token-id list into text chunks the browser can append.

    GPT-2 uses byte-level BPE, so a single token can be an incomplete UTF-8
    sequence; `decode` then ends in U+FFFD. We hold that tail back until the
    next token completes the character, then emit it.
    """

    def __init__(self, tokenizer, initial_ids: list[int]):
        self._tokenizer = tokenizer
        self._ids = list(initial_ids)
        self._emitted = len(self._decode(self._ids))

    def _decode(self, ids: list[int]) -> str:
        return self._tokenizer.decode(ids)

    def push(self, new_ids: list[int]) -> str:
        self._ids.extend(new_ids)
        full = self._decode(self._ids)
        if full.endswith("\ufffd"):
            # Incomplete multi-byte character: wait for the next token.
            return ""
        chunk = full[self._emitted:]
        self._emitted = len(full)
        return chunk

    def flush(self) -> str:
        full = self._decode(self._ids)
        chunk = full[self._emitted:]
        self._emitted = len(full)
        return chunk


class MetricsCollector:
    """Rolling TTFT / ITL / throughput samples plus the latest engine snapshot."""

    def __init__(
        self,
        *,
        rate_window_s: float = 2.0,
        itl_samples: int = 500,
        ttft_samples: int = 100,
    ):
        self.rates = RateWindow(rate_window_s)
        self._itl = deque(maxlen=itl_samples)
        self._ttft = deque(maxlen=ttft_samples)
        self._last_token_at: dict[int, float] = {}

        # Latest engine snapshot (from StepStats); zeros until the first step.
        self.batch_size = 0
        self.running = 0
        self.waiting = 0
        self.free_blocks = 0
        self.total_blocks = 0
        self.step_ms_last = 0.0
        self.tokens_total = 0
        self.active_requests = 0
        self.requests_total = 0

    # -- request lifecycle -------------------------------------------------
    def request_submitted(self) -> None:
        self.active_requests += 1
        self.requests_total += 1

    def request_finished(self, request_id: int) -> None:
        self._last_token_at.pop(request_id, None)
        self.active_requests = max(0, self.active_requests - 1)

    def record_token(self, request_id: int, ts: float, n: int = 1) -> None:
        """One or more tokens for `request_id` became visible at `ts`."""
        self.rates.add(ts, n)
        self.tokens_total += n
        last = self._last_token_at.get(request_id)
        if last is not None:
            # Inter-token latency: gap since this request's previous token.
            # A step can produce several tokens (prefill emits one, decode one),
            # so divide by n to stay per-token when n > 1.
            self._itl.append((ts - last) * 1000.0 / max(n, 1))
        self._last_token_at[request_id] = ts

    def record_ttft(self, seconds: float) -> None:
        self._ttft.append(seconds * 1000.0)

    # -- engine snapshot ---------------------------------------------------
    def record_step(self, stats, ts: float) -> None:
        self.batch_size = stats.batch_size
        self.running = stats.running
        self.waiting = stats.waiting
        self.free_blocks = stats.free_blocks
        self.total_blocks = stats.total_blocks
        self.step_ms_last = stats.step_time_s * 1000.0

    def note_idle(self) -> None:
        """No work in the engine: the decode batch is genuinely zero."""
        self.batch_size = 0
        self.step_ms_last = 0.0

    # -- snapshot ----------------------------------------------------------
    def snapshot(self, now: float) -> dict:
        itl = sorted(self._itl)
        ttft = sorted(self._ttft)
        used = self.total_blocks - self.free_blocks
        return {
            "tokens_per_sec": round(self.rates.rate(now), 2),
            "itl_ms_p50": round(percentile(itl, 50), 2) if itl else None,
            "itl_ms_p95": round(percentile(itl, 95), 2) if itl else None,
            "itl_samples": len(itl),
            "ttft_ms_p50": round(percentile(ttft, 50), 2) if ttft else None,
            "ttft_ms_last": round(self._ttft[-1], 2) if self._ttft else None,
            "batch_size": self.batch_size,
            "running": self.running,
            "waiting": self.waiting,
            "free_blocks": self.free_blocks,
            "total_blocks": self.total_blocks,
            "kv_used_blocks": used,
            "kv_used_pct": round(100.0 * used / self.total_blocks, 1) if self.total_blocks else 0.0,
            "step_ms_last": round(self.step_ms_last, 3),
            "tokens_total": self.tokens_total,
            "active_requests": self.active_requests,
            "requests_total": self.requests_total,
        }
