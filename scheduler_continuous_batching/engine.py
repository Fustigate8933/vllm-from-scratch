"""
Engine: ties scheduler + paged KV cache + model forward together.

Each step():
    1. Free finished requests
    2. Schedule (decide who prefills, who decodes)
    3. Run forward passes
    4. Collect output tokens
"""

import time
from dataclasses import dataclass, field

import torch
import torch.nn.functional as F
from kvcache_paged.generate import PagedKVCache
from scheduler_continuous_batching.scheduler import Scheduler, SchedulerOutput
from scheduler_continuous_batching.request import SequenceRequest, SequenceStatus


@dataclass
class StepStats:
    """Honest per-step record, filled in by LLMEngine.step().

    The demo server (and anyone else) can read `engine.last_step_stats` after
    each step to get the engine's own view of what happened: which requests
    advanced, which tokens were produced, how big the decode batch was, and how
    many KV blocks / queue slots were in use. Nothing here is estimated.
    """

    step_index: int
    prefill_request_ids: list[int] = field(default_factory=list)
    decode_request_ids: list[int] = field(default_factory=list)
    # request_id -> tokens appended to output_tokens during this step
    new_tokens: dict[int, list[int]] = field(default_factory=dict)
    finished_request_ids: list[int] = field(default_factory=list)
    batch_size: int = 0          # sequences in the batched decode pass
    running: int = 0             # requests the scheduler holds as running
    waiting: int = 0             # requests still queued for admission
    free_blocks: int = 0         # KV blocks currently on the free list
    total_blocks: int = 0        # KV blocks in the pool
    step_time_s: float = 0.0


class LLMEngine:
    def __init__(self, weights: dict, block_size: int = 16, num_blocks: int = 64, max_batch_size: int = 8, device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = weights
        self.device = device
        self.block_size = block_size
        self.n_heads = weights["n_heads"]
        self.d_model = weights["d_model"]
        self.d_head = self.d_model // self.n_heads
        self.n_layers = weights["n_layers"]

        self.scheduler = Scheduler(block_size, num_blocks, max_batch_size)
        self.kv_cache = PagedKVCache(num_blocks, block_size, self.n_layers, self.n_heads, self.d_head, device)
        self.next_request_id = 0
        self.step_count = 0
        self.last_step_stats: StepStats | None = None

    def add_request(self, prompt_tokens: list[int], max_new_tokens: int = 50) -> int:
        req_id = self.next_request_id
        self.next_request_id += 1
        req = SequenceRequest(request_id=req_id, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens)
        self.scheduler.add_request(req)
        return req_id

    def _forward_one_token(self, token_id: int, pos: int, block_table_ids: list[int]) -> int:
        """
        Run a single token through the model using paged KV cache.
        Writes K,V to cache, reads full history, returns next token id.
        """
        w = self.weights
        n_heads = self.n_heads
        d_model = self.d_model
        d_head = self.d_head

        token_t = torch.tensor([[token_id]], device=self.device)
        x = w["wte"][token_t] + w["wpe"][pos:pos+1]  # (1, 1, 768)

        # Which block and slot does this token write to?
        block_idx = pos // self.block_size
        slot = pos % self.block_size
        physical_block = block_table_ids[block_idx]

        for layer in range(self.n_layers):
            b = f"blocks.{layer}"

            ln1 = F.layer_norm(x, (d_model,), w[f"{b}.ln1.weight"], w[f"{b}.ln1.bias"])
            qkv = ln1 @ w[f"{b}.attn.c_attn.weight"] + w[f"{b}.attn.c_attn.bias"]
            q, k_new, v_new = qkv.split(d_model, dim=-1)

            # Reshape into heads
            q = q.view(1, 1, n_heads, d_head).transpose(1, 2)  # (1, n_heads, 1, d_head)
            k_heads = k_new.view(n_heads, d_head)               # (n_heads, d_head)
            v_heads = v_new.view(n_heads, d_head)

            # Write to paged cache
            self.kv_cache.write(layer, physical_block, slot, k_heads, v_heads)

            # Read full K,V history from scattered blocks
            k_full, v_full = self._read_kv(layer, block_table_ids, pos + 1)

            # Attention
            attn = q @ k_full.transpose(-2, -1) / (d_head ** 0.5)
            attn = F.softmax(attn, dim=-1)
            out = attn @ v_full

            out = out.transpose(1, 2).contiguous().view(1, 1, d_model)
            out = out @ w[f"{b}.attn.c_proj.weight"] + w[f"{b}.attn.c_proj.bias"]
            x = x + out

            # MLP
            ln2 = F.layer_norm(x, (d_model,), w[f"{b}.ln2.weight"], w[f"{b}.ln2.bias"])
            h = ln2 @ w[f"{b}.mlp.c_fc.weight"] + w[f"{b}.mlp.c_fc.bias"]
            h = F.gelu(h, approximate="tanh")
            h = h @ w[f"{b}.mlp.c_proj.weight"] + w[f"{b}.mlp.c_proj.bias"]
            x = x + h

        x = F.layer_norm(x, (d_model,), w["ln_f.weight"], w["ln_f.bias"])
        logits = x @ w["wte"].T
        return torch.argmax(logits[0, -1, :]).item()

    def _read_kv(self, layer: int, block_table_ids: list[int], seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather K,V for a sequence from scattered physical blocks."""
        k_parts = []
        v_parts = []
        remaining = seq_len

        for logical_idx in range(len(block_table_ids)):
            if remaining <= 0:
                break
            phys_id = block_table_ids[logical_idx]
            n_tokens = min(self.block_size, remaining)

            k_parts.append(self.kv_cache.k_cache[layer, phys_id, :n_tokens])
            v_parts.append(self.kv_cache.v_cache[layer, phys_id, :n_tokens])
            remaining -= n_tokens

        k = torch.cat(k_parts, dim=0)  # (seq_len, n_heads, d_head)
        v = torch.cat(v_parts, dim=0)

        # → (1, n_heads, seq_len, d_head)
        k = k.permute(1, 0, 2).unsqueeze(0)
        v = v.permute(1, 0, 2).unsqueeze(0)
        return k, v

    def step(self) -> list[SequenceRequest]:
        """One engine iteration.

        Also records a `StepStats` in `self.last_step_stats` so callers can
        report real per-step numbers without re-deriving them.
        """
        t0 = time.perf_counter()

        # 1. Free finished
        finished = self.scheduler.free_finished()

        # 2. Schedule
        sched_output = self.scheduler.schedule()

        # Token counts before any generation, so new_tokens is exact.
        lens_before = {
            req.request_id: len(req.output_tokens)
            for req in (*sched_output.prefill_requests, *sched_output.decode_requests)
        }

        # 3. Prefill new requests (process all prompt tokens, get first output)
        for req in sched_output.prefill_requests:
            token_ids = req.prompt_tokens if req.prompt_tokens else [50256]
            next_token = None
            for pos, token_id in enumerate(token_ids):
                next_token = self._forward_one_token(token_id, pos, req.block_table_ids)
            req.output_tokens.append(next_token)

        # 4. Decode running requests — BATCHED forward pass
        decode_reqs = sched_output.decode_requests

        if decode_reqs:
            next_tokens = self._batched_decode(decode_reqs)
            for req, next_token in zip(decode_reqs, next_tokens):
                req.output_tokens.append(next_token)

        # 5. Record what this step actually did
        new_tokens = {}
        for req in (*sched_output.prefill_requests, *decode_reqs):
            before = lens_before.get(req.request_id, 0)
            produced = req.output_tokens[before:]
            if produced:
                new_tokens[req.request_id] = produced

        elapsed = time.perf_counter() - t0
        self.step_count += 1
        self.last_step_stats = StepStats(
            step_index=self.step_count,
            prefill_request_ids=[req.request_id for req in sched_output.prefill_requests],
            decode_request_ids=[req.request_id for req in decode_reqs],
            new_tokens=new_tokens,
            finished_request_ids=[req.request_id for req in finished],
            batch_size=len(decode_reqs),
            running=len(self.scheduler.running),
            waiting=len(self.scheduler.waiting),
            free_blocks=self.scheduler.num_free_blocks,
            total_blocks=self.scheduler.num_blocks,
            step_time_s=elapsed,
        )

        return finished

    def _batched_decode(self, reqs: list[SequenceRequest]) -> list[int]:
        """
        Process all decode requests in ONE forward pass.

        Challenge: each sequence has a different KV cache length.
        Solution: pad attention to max_seq_len, mask out padding.

        Attention is the hard part: each sequence attends to different-length history.
        We pad K,V to the longest sequence and mask.
        """
        w = self.weights
        n_heads = self.n_heads
        d_model = self.d_model
        d_head = self.d_head
        B = len(reqs)

        # Gather tokens, positions, block tables
        token_ids = [req.output_tokens[-1] for req in reqs]
        positions = [req.num_tokens - 1 for req in reqs]
        max_seq_len = max(pos + 1 for pos in positions)

        # Embed all tokens at once: (B, 1, 768)
        token_t = torch.tensor(token_ids, device=self.device).unsqueeze(1)  # (B, 1)
        pos_t = torch.tensor(positions, device=self.device)  # (B,)
        x = w["wte"][token_t] + w["wpe"][pos_t].unsqueeze(1)  # (B, 1, 768)

        # Write positions for cache
        block_idxs = [p // self.block_size for p in positions]
        slots = [p % self.block_size for p in positions]
        phys_blocks = [req.block_table_ids[block_idxs[i]] for i, req in enumerate(reqs)]

        for layer in range(self.n_layers):
            b = f"blocks.{layer}"

            ln1 = F.layer_norm(x, (d_model,), w[f"{b}.ln1.weight"], w[f"{b}.ln1.bias"])
            qkv = ln1 @ w[f"{b}.attn.c_attn.weight"] + w[f"{b}.attn.c_attn.bias"]  # (B, 1, 2304)
            q, k_new, v_new = qkv.split(d_model, dim=-1)  # each (B, 1, 768)

            # Reshape Q into heads: (B, n_heads, 1, d_head)
            q = q.view(B, 1, n_heads, d_head).transpose(1, 2)

            # Write each sequence's new K,V to its block and gather full history
            # This part is per-sequence (different block tables)
            k_padded = torch.zeros(B, n_heads, max_seq_len, d_head, device=self.device)
            v_padded = torch.zeros(B, n_heads, max_seq_len, d_head, device=self.device)
            attn_mask = torch.zeros(B, 1, 1, max_seq_len, device=self.device)  # 0 = attend, -inf = ignore

            for i, req in enumerate(reqs):
                # Write new K,V
                k_heads = k_new[i].view(n_heads, d_head)
                v_heads = v_new[i].view(n_heads, d_head)
                self.kv_cache.write(layer, phys_blocks[i], slots[i], k_heads, v_heads)

                # Read full history
                seq_len = positions[i] + 1
                k_full, v_full = self._read_kv(layer, req.block_table_ids, seq_len)
                # k_full: (1, n_heads, seq_len, d_head)
                k_padded[i, :, :seq_len, :] = k_full[0]
                v_padded[i, :, :seq_len, :] = v_full[0]
                # Mask out padding positions
                attn_mask[i, 0, 0, seq_len:] = float("-inf")

            # Batched attention: (B, n_heads, 1, max_seq_len)
            attn = q @ k_padded.transpose(-2, -1) / (d_head ** 0.5)
            attn = attn + attn_mask
            attn = F.softmax(attn, dim=-1)
            out = attn @ v_padded  # (B, n_heads, 1, d_head)

            out = out.transpose(1, 2).contiguous().view(B, 1, d_model)
            out = out @ w[f"{b}.attn.c_proj.weight"] + w[f"{b}.attn.c_proj.bias"]
            x = x + out

            # MLP — trivially batched
            ln2 = F.layer_norm(x, (d_model,), w[f"{b}.ln2.weight"], w[f"{b}.ln2.bias"])
            h = ln2 @ w[f"{b}.mlp.c_fc.weight"] + w[f"{b}.mlp.c_fc.bias"]
            h = F.gelu(h, approximate="tanh")
            h = h @ w[f"{b}.mlp.c_proj.weight"] + w[f"{b}.mlp.c_proj.bias"]
            x = x + h

        x = F.layer_norm(x, (d_model,), w["ln_f.weight"], w["ln_f.bias"])
        logits = x @ w["wte"].T  # (B, 1, vocab_size)
        next_tokens = torch.argmax(logits[:, -1, :], dim=-1).tolist()  # list of B ints
        return next_tokens

    def run_to_completion(self) -> list[SequenceRequest]:
        """Run step() until all requests are finished."""
        finished = []
        while self.scheduler.has_pending_work:
            newly_done = self.step()
            finished.extend(newly_done)
        return finished


def benchmark(weights: dict, tokenizer, device: str) -> dict:
    """Benchmark for the run_all harness."""
    import time

    engine = LLMEngine(weights, device=device)

    prompts = [
        "The meaning of life is",
        "Once upon a time in a land far away",
        "The quick brown fox",
        "In machine learning, the transformer architecture",
        "To be or not to be",
        "The capital of France is",
        "Artificial intelligence will",
        "The best programming language is",
    ]

    for prompt in prompts:
        tokens = tokenizer.encode(prompt)
        engine.add_request(tokens, max_new_tokens=50)

    start = time.perf_counter()
    finished = engine.run_to_completion()
    elapsed = time.perf_counter() - start

    total_tokens = sum(len(r.output_tokens) for r in finished)

    return {
        "phase": "phase4_scheduler",
        "num_requests": len(prompts),
        "total_output_tokens": total_tokens,
        "elapsed_s": round(elapsed, 4),
        "tok_per_sec": round(total_tokens / elapsed, 1),
        "requests_per_sec": round(len(prompts) / elapsed, 2),
    }
