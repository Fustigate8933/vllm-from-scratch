"""
Scheduler: decides which requests to run each iteration.
"""

import math
from scheduler_continuous_batching.request import SequenceRequest, SequenceStatus


class SchedulerOutput:
    """What the scheduler decided for this iteration."""

    def __init__(self):
        self.prefill_requests: list[SequenceRequest] = []
        self.decode_requests: list[SequenceRequest] = []
        self.preempted_requests: list[SequenceRequest] = []


class Scheduler:
    def __init__(self, block_size: int, num_blocks: int, max_batch_size: int = 8):
        self.block_size = block_size
        self.num_blocks = num_blocks
        self.max_batch_size = max_batch_size

        # Three queues
        self.waiting: list[SequenceRequest] = []
        self.running: list[SequenceRequest] = []

        # Track which blocks are allocated (simple free list)
        self.free_block_ids: list[int] = list(range(num_blocks))

    def add_request(self, request: SequenceRequest):
        self.waiting.append(request)

    def allocate_block(self) -> int:
        """Pop a free block. Raises if none available."""
        if not self.free_block_ids:
            raise RuntimeError("Out of blocks")
        return self.free_block_ids.pop()

    def free_blocks(self, block_ids: list[int]):
        self.free_block_ids.extend(block_ids)

    def blocks_needed_for_prefill(self, req: SequenceRequest) -> int:
        """How many blocks needed to store the full prompt."""
        return math.ceil(len(req.prompt_tokens) / self.block_size)

    def blocks_needed_for_decode(self, req: SequenceRequest) -> int:
        """Does this decode step need a new block? (current block full)"""
        total_tokens = req.num_tokens
        # If total_tokens is exactly a multiple of block_size, we need a new block
        if total_tokens % self.block_size == 0:
            return 1
        return 0

    def schedule(self) -> SchedulerOutput:
        """
        One scheduling decision. FCFS, no preemption (simplified).

        1. Running requests that need a new block → allocate
        2. Waiting requests → admit if enough free blocks and under batch limit
        """
        output = SchedulerOutput()

        # --- Handle running requests (decode) ---
        for req in self.running:
            needed = self.blocks_needed_for_decode(req)
            if needed:
                if len(self.free_block_ids) >= needed:
                    block_id = self.allocate_block()
                    req.block_table_ids.append(block_id)
                else:
                    # Can't allocate — stall this request
                    # (Real vLLM would preempt lowest priority here)
                    continue
            output.decode_requests.append(req)

        # --- Admit waiting requests (prefill) ---
        while self.waiting and len(self.running) + len(output.prefill_requests) < self.max_batch_size:
            req = self.waiting[0]
            needed = self.blocks_needed_for_prefill(req)

            if len(self.free_block_ids) >= needed:
                self.waiting.pop(0)
                req.status = SequenceStatus.RUNNING

                # Allocate blocks for the prompt
                for _ in range(needed):
                    block_id = self.allocate_block()
                    req.block_table_ids.append(block_id)

                output.prefill_requests.append(req)
                self.running.append(req)
            else:
                break  # FCFS: don't skip

        return output

    def free_finished(self) -> list[SequenceRequest]:
        """Remove finished sequences, free their blocks."""
        finished = []
        still_running = []

        for req in self.running:
            if req.is_finished:
                req.status = SequenceStatus.FINISHED
                self.free_blocks(req.block_table_ids)
                finished.append(req)
            else:
                still_running.append(req)

        self.running = still_running
        return finished

    @property
    def num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    @property
    def has_pending_work(self) -> bool:
        return len(self.waiting) > 0 or len(self.running) > 0
