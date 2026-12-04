"""End-to-end tests for the demo's async runtime, using a fake engine.

The fake reuses the real FCFS `Scheduler` and emits real `StepStats` objects, so
the event plumbing, batching visibility and metric bookkeeping are exercised
without downloading GPT-2.
"""

import asyncio

import pytest

from demo.runtime import Runtime
from scheduler_continuous_batching.engine import StepStats
from scheduler_continuous_batching.request import SequenceRequest
from scheduler_continuous_batching.scheduler import Scheduler


class FakeTokenizer:
    model_max_length = 1024

    def encode(self, text):
        return [1000 + ord(ch) for ch in text]

    def decode(self, ids):
        return "".join(chr(i - 1000) for i in ids)


class FakeEngine:
    """Minimal engine-shaped object: same scheduler, one token per request/step."""

    def __init__(self, max_batch_size=4, num_blocks=64, block_size=16):
        self.scheduler = Scheduler(block_size=block_size, num_blocks=num_blocks, max_batch_size=max_batch_size)
        self.last_step_stats = None
        self.step_count = 0
        self._next_id = 0

    def add_request(self, prompt_tokens, max_new_tokens=8):
        request_id = self._next_id
        self._next_id += 1
        self.scheduler.add_request(SequenceRequest(request_id, list(prompt_tokens), max_new_tokens))
        return request_id

    def _next_token(self, request_id):
        return 2000 + request_id

    def step(self):
        finished = self.scheduler.free_finished()
        sched = self.scheduler.schedule()
        new_tokens = {}

        for req in sched.prefill_requests:
            token = self._next_token(req.request_id)
            req.output_tokens.append(token)
            new_tokens[req.request_id] = [token]

        for req in sched.decode_requests:
            token = self._next_token(req.request_id)
            req.output_tokens.append(token)
            new_tokens[req.request_id] = [token]

        self.step_count += 1
        self.last_step_stats = StepStats(
            step_index=self.step_count,
            prefill_request_ids=[r.request_id for r in sched.prefill_requests],
            decode_request_ids=[r.request_id for r in sched.decode_requests],
            new_tokens=new_tokens,
            finished_request_ids=[r.request_id for r in finished],
            batch_size=len(sched.decode_requests),
            running=len(self.scheduler.running),
            waiting=len(self.scheduler.waiting),
            free_blocks=self.scheduler.num_free_blocks,
            total_blocks=self.scheduler.num_blocks,
            step_time_s=0.001,
        )
        return finished


async def _drain_until_done(queue, expected_done, timeout=5.0, max_events=2000):
    events = []
    deadline = asyncio.get_running_loop().time() + timeout
    while len([e for e in events if e["type"] == "request_done"]) < expected_done:
        remaining = deadline - asyncio.get_running_loop().time()
        if remaining <= 0:
            raise AssertionError(f"timed out; got {len(events)} events: {[e['type'] for e in events][-10:]}")
        if len(events) > max_events:
            raise AssertionError("event flood")
        events.append(await asyncio.wait_for(queue.get(), timeout=remaining))
    return events


def test_runtime_streams_tokens_and_exposes_real_batch_size():
    async def scenario():
        runtime = Runtime(FakeEngine(max_batch_size=4), FakeTokenizer(), device="cpu", metrics_interval_s=0)
        await runtime.start()
        queue = runtime.bus.subscribe()
        try:
            first = runtime.submit("hello", max_new_tokens=6)
            assert first.prompt_tokens == 5
            assert first.max_new_tokens == 6

            # Fire a burst while `first` is already in flight: the scheduler has
            # to batch them, which must show up as batch_size > 1 in the metrics.
            burst = runtime.submit_burst(3, max_new_tokens=6)
            assert [s.request_id for s in burst] == [1, 2, 3]

            events = await _drain_until_done(queue, expected_done=4)
        finally:
            await runtime.stop()
            runtime.bus.unsubscribe(queue)

        started = [e for e in events if e["type"] == "request_started"]
        assert {e["id"] for e in started} == {0, 1, 2, 3}

        metric_events = [e for e in events if e["type"] == "metrics"]
        assert metric_events, "no metrics events were published"
        assert max(e["batch_size"] for e in metric_events) >= 2, "burst did not batch"
        assert max(e["waiting"] for e in metric_events) >= 1, "burst never queued"

        # Every request streamed exactly its max_new_tokens tokens of text.
        done = {e["id"]: e for e in events if e["type"] == "request_done"}
        assert set(done) == {0, 1, 2, 3}
        token_events = [e for e in events if e["type"] == "token"]
        per_request = {}
        for e in token_events:
            per_request[e["id"]] = per_request.get(e["id"], "") + e["text"]
        for request_id in (0, 1, 2, 3):
            assert len(per_request[request_id]) == 6, per_request
            assert done[request_id]["tokens"] == 6
            assert done[request_id]["ttft_ms"] is not None
            assert done[request_id]["reason"] == "max_new_tokens"

    asyncio.run(scenario())


def test_runtime_finishes_on_eos_token():
    class EosEngine(FakeEngine):
        def _next_token(self, request_id):
            return 50256  # GPT-2 EOS

    async def scenario():
        runtime = Runtime(EosEngine(), FakeTokenizer(), device="cpu", metrics_interval_s=0)
        await runtime.start()
        queue = runtime.bus.subscribe()
        try:
            runtime.submit("hello", max_new_tokens=20)
            events = await _drain_until_done(queue, expected_done=1)
        finally:
            await runtime.stop()
            runtime.bus.unsubscribe(queue)

        done = [e for e in events if e["type"] == "request_done"][0]
        assert done["reason"] == "eos"
        assert done["tokens"] == 1

    asyncio.run(scenario())


def test_submit_rejects_blank_prompt_and_clamps_tokens():
    runtime = Runtime(FakeEngine(), FakeTokenizer(), device="cpu")
    with pytest.raises(ValueError):
        runtime.submit("   ", max_new_tokens=8)

    submission = runtime.submit("hi", max_new_tokens=5000)
    assert submission.max_new_tokens == 1024 - 2
    assert submission.notes  # clamped note is surfaced to the caller
