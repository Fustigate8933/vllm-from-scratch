"""CPU-only scheduler tests: block accounting for decode steps.

These need neither torch weights nor a GPU; the scheduler is plain Python.
"""

from scheduler_continuous_batching.request import SequenceRequest
from scheduler_continuous_batching.scheduler import Scheduler


def test_full_prompt_block_still_gets_a_block_for_the_first_decode():
    """prompt_len == block_size must not IndexError on the first decode step.

    Prefill consumes ceil(16 / 16) = 1 block. The token generated during
    prefill sits at position 16, i.e. in the *next* logical block, so the
    decode step has to allocate one more block before indexing
    block_table_ids[pos // block_size].
    """
    block_size = 16
    scheduler = Scheduler(block_size=block_size, num_blocks=8, max_batch_size=4)
    request = SequenceRequest(request_id=0, prompt_tokens=list(range(16)), max_new_tokens=4)
    scheduler.add_request(request)

    prefill = scheduler.schedule()
    assert prefill.prefill_requests == [request]
    assert len(request.block_table_ids) == 1

    # Prefill appends the first generated token; it will be decoded at
    # position 16 on the next step.
    request.output_tokens.append(1234)
    assert request.num_tokens == 17
    assert scheduler.blocks_needed_for_decode(request) == 1

    decode = scheduler.schedule()
    assert decode.decode_requests == [request]
    assert len(request.block_table_ids) == 2

    # What the engine does for every decode request.
    position = request.num_tokens - 1
    assert request.block_table_ids[position // block_size] is not None

    # A second decode step stays inside the freshly allocated block.
    request.output_tokens.append(5678)
    assert scheduler.blocks_needed_for_decode(request) == 0


if __name__ == "__main__":
    test_full_prompt_block_still_gets_a_block_for_the_first_decode()
    print("OK: test_full_prompt_block_still_gets_a_block_for_the_first_decode")
