"""Unit tests for the demo's measured metrics (no torch, no model download)."""

import pytest

from demo.metrics import IncrementalText, MetricsCollector, RateWindow, percentile


class FakeTokenizer:
    """One character per token, so chunk maths is obvious."""

    model_max_length = 1024

    def encode(self, text):
        return [1000 + ord(ch) for ch in text]

    def decode(self, ids):
        return "".join(chr(i - 1000) for i in ids)


class PartialUtf8Tokenizer:
    """Token 2 is the first half of one character; it only decodes to text
    once token 3 arrives. Matches how byte-level BPE handles split UTF-8."""

    model_max_length = 1024

    def encode(self, text):
        return [1]

    def decode(self, ids):
        out = []
        i = 0
        while i < len(ids):
            if ids[i] == 2 and i + 1 < len(ids) and ids[i + 1] == 3:
                out.append("é")
                i += 2
            elif ids[i] == 2:
                out.append("\ufffd")
                i += 1
            elif ids[i] == 1:
                out.append("a")
                i += 1
            else:  # pragma: no cover - test helper
                i += 1
        return "".join(out)


def test_percentile_matches_linear_interpolation():
    values = [1.0, 2.0, 3.0, 4.0]
    assert percentile(values, 0) == 1.0
    assert percentile(values, 100) == 4.0
    assert percentile(values, 50) == pytest.approx(2.5)
    assert percentile([7.0], 95) == 7.0
    with pytest.raises(ValueError):
        percentile([], 50)


def test_rate_window_expires_old_samples():
    window = RateWindow(window_s=2.0)
    window.add(0.0, 4)
    window.add(1.0, 2)
    assert window.rate(2.0) == pytest.approx(3.0)  # 6 tokens / 2 s
    assert window.rate(2.5) == pytest.approx(1.0)  # only the t=1.0 sample survives
    assert window.rate(100.0) == 0.0


def test_incremental_text_only_emits_new_characters():
    tokenizer = FakeTokenizer()
    prompt_ids = tokenizer.encode("Hi ")
    text = IncrementalText(tokenizer, prompt_ids)
    assert text.push(tokenizer.encode("the")) == "the"
    assert text.push(tokenizer.encode("re")) == "re"


def test_incremental_text_holds_back_incomplete_characters():
    tokenizer = PartialUtf8Tokenizer()
    text = IncrementalText(tokenizer, [1])
    # Token 2 is still incomplete: decode ends in U+FFFD, so nothing is emitted.
    assert text.push([2]) == ""
    # Once the continuation arrives the full character is released.
    assert text.push([3]) == "é"
    assert text.flush() == ""


def test_metrics_collector_reports_itl_ttft_and_engine_snapshot():
    metrics = MetricsCollector(rate_window_s=2.0)
    metrics.request_submitted()
    metrics.record_ttft(0.050)
    metrics.record_token(7, 1.000)  # first token: TTFT only, no ITL
    metrics.record_token(7, 1.125)  # ITL 125 ms
    metrics.record_token(7, 1.130)  # ITL 5 ms

    class Stats:
        batch_size = 3
        running = 3
        waiting = 1
        free_blocks = 40
        total_blocks = 64
        step_time_s = 0.012

    metrics.record_step(Stats(), ts=1.130)

    snap = metrics.snapshot(now=1.130)
    assert snap["itl_ms_p50"] == pytest.approx(65.0)
    assert snap["itl_ms_p95"] == pytest.approx(119.0)
    assert snap["itl_samples"] == 2
    assert snap["ttft_ms_p50"] == pytest.approx(50.0)
    assert snap["ttft_ms_last"] == pytest.approx(50.0)
    assert snap["batch_size"] == 3
    assert snap["waiting"] == 1
    assert snap["free_blocks"] == 40
    assert snap["kv_used_blocks"] == 24
    assert snap["kv_used_pct"] == pytest.approx(37.5)
    assert snap["tokens_total"] == 3

    metrics.request_finished(7)
    assert metrics.snapshot(now=1.2)["active_requests"] == 0


def test_metrics_collector_idle_clears_batch_size():
    metrics = MetricsCollector()

    class Stats:
        batch_size = 5
        running = 5
        waiting = 0
        free_blocks = 60
        total_blocks = 64
        step_time_s = 0.01

    metrics.record_step(Stats(), ts=0.0)
    metrics.note_idle()
    snap = metrics.snapshot(now=0.0)
    assert snap["batch_size"] == 0
    assert snap["total_blocks"] == 64  # last known pool geometry is kept
