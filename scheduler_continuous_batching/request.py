"""
Phase 4: Continuous Batching + Scheduler.

Key insight: don't wait for a batch to finish before starting new requests.
At every iteration, the scheduler decides which requests to run — some prefilling,
some decoding, some just arrived, some about to finish.

This maximizes GPU utilization: the GPU is never idle waiting for one long request.
"""

from dataclasses import dataclass, field
from enum import Enum


class SequenceStatus(Enum):
    WAITING = "waiting"       # In queue, not yet started
    RUNNING = "running"       # Actively being decoded
    SWAPPED = "swapped"      # Preempted, KV blocks moved to CPU
    FINISHED = "finished"    # Generation complete


@dataclass
class SequenceRequest:
    """A single generation request tracked by the scheduler."""
    request_id: int
    prompt_tokens: list[int]
    max_new_tokens: int
    status: SequenceStatus = SequenceStatus.WAITING
    output_tokens: list[int] = field(default_factory=list)
    block_table_ids: list[int] = field(default_factory=list)  # physical block ids

    @property
    def num_tokens(self) -> int:
        """Total tokens so far (prompt + generated)."""
        return len(self.prompt_tokens) + len(self.output_tokens)

    @property
    def is_prefill(self) -> bool:
        """True if this request hasn't been prefilled yet."""
        return len(self.output_tokens) == 0 and self.status == SequenceStatus.RUNNING

    @property
    def is_finished(self) -> bool:
        return (
            self.status == SequenceStatus.FINISHED
            or len(self.output_tokens) >= self.max_new_tokens
            or (len(self.output_tokens) > 0 and self.output_tokens[-1] == 50256)
        )
