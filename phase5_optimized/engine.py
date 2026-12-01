"""
Phase 5: Engine using Triton-fused PagedAttention.

Same architecture as Phase 4 (scheduler + paged KV cache + batched decode),
but replaces the Python gather + PyTorch attention with a single Triton kernel.
"""

import torch
import torch.nn.functional as F
from models.gpt2_loader import load_gpt2_weights
from kvcache_paged.generate import PagedKVCache
from scheduler_continuous_batching.scheduler import Scheduler, SchedulerOutput
from scheduler_continuous_batching.request import SequenceRequest, SequenceStatus
from phase5_optimized.triton_paged_attention import paged_attention_triton


class TritonLLMEngine:
    def __init__(self, weights: dict, block_size: int = 16, num_blocks: int = 64, max_batch_size: int = 8, device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.weights = weights
        self.device = device
        self.block_size = block_size
        self.n_heads = weights["n_heads"]
        self.d_model = weights["d_model"]
        self.d_head = self.d_model // self.n_heads
        self.n_layers = weights["n_layers"]
        self.max_batch_size = max_batch_size

        self.scheduler = Scheduler(block_size, num_blocks, max_batch_size)
        self.kv_cache = PagedKVCache(num_blocks, block_size, self.n_layers, self.n_heads, self.d_head, device)
        self.next_request_id = 0

    def add_request(self, prompt_tokens: list[int], max_new_tokens: int = 50) -> int:
        req_id = self.next_request_id
        self.next_request_id += 1
        req = SequenceRequest(request_id=req_id, prompt_tokens=prompt_tokens, max_new_tokens=max_new_tokens)
        self.scheduler.add_request(req)
        return req_id

    def _forward_one_token(self, token_id: int, pos: int, block_table_ids: list[int]):
        """Single token forward for prefill (writes to cache, returns logits)."""
        w = self.weights
        n_heads = self.n_heads
        d_model = self.d_model
        d_head = self.d_head

        token_t = torch.tensor([[token_id]], device=self.device)
        x = w["wte"][token_t] + w["wpe"][pos:pos+1]

        block_idx = pos // self.block_size
        slot = pos % self.block_size
        physical_block = block_table_ids[block_idx]

        for layer in range(self.n_layers):
            b = f"blocks.{layer}"
            ln1 = F.layer_norm(x, (d_model,), w[f"{b}.ln1.weight"], w[f"{b}.ln1.bias"])
            qkv = ln1 @ w[f"{b}.attn.c_attn.weight"] + w[f"{b}.attn.c_attn.bias"]
            q, k_new, v_new = qkv.split(d_model, dim=-1)

            k_heads = k_new.view(n_heads, d_head)
            v_heads = v_new.view(n_heads, d_head)
            self.kv_cache.write(layer, physical_block, slot, k_heads, v_heads)

            # For prefill we still use simple attention (sequential token-by-token)
            q = q.view(1, 1, n_heads, d_head).transpose(1, 2)
            k_full, v_full = self._read_kv(layer, block_table_ids, pos + 1)
            attn = q @ k_full.transpose(-2, -1) / (d_head ** 0.5)
            attn = F.softmax(attn, dim=-1)
            out = attn @ v_full

            out = out.transpose(1, 2).contiguous().view(1, 1, d_model)
            out = out @ w[f"{b}.attn.c_proj.weight"] + w[f"{b}.attn.c_proj.bias"]
            x = x + out

            ln2 = F.layer_norm(x, (d_model,), w[f"{b}.ln2.weight"], w[f"{b}.ln2.bias"])
            h = ln2 @ w[f"{b}.mlp.c_fc.weight"] + w[f"{b}.mlp.c_fc.bias"]
            h = F.gelu(h, approximate="tanh")
            h = h @ w[f"{b}.mlp.c_proj.weight"] + w[f"{b}.mlp.c_proj.bias"]
            x = x + h

        x = F.layer_norm(x, (d_model,), w["ln_f.weight"], w["ln_f.bias"])
        logits = x @ w["wte"].T
        return torch.argmax(logits[0, -1, :]).item()

    def _read_kv(self, layer: int, block_table_ids: list[int], seq_len: int):
        """Gather K,V (used for prefill only)."""
        k_parts, v_parts = [], []
        remaining = seq_len
        for logical_idx in range(len(block_table_ids)):
            if remaining <= 0:
                break
            phys_id = block_table_ids[logical_idx]
            n_tokens = min(self.block_size, remaining)
            k_parts.append(self.kv_cache.k_cache[layer, phys_id, :n_tokens])
            v_parts.append(self.kv_cache.v_cache[layer, phys_id, :n_tokens])
            remaining -= n_tokens
        k = torch.cat(k_parts, dim=0).permute(1, 0, 2).unsqueeze(0)
        v = torch.cat(v_parts, dim=0).permute(1, 0, 2).unsqueeze(0)
        return k, v

    def _batched_decode_triton(self, reqs: list[SequenceRequest]) -> list[int]:
        """
        Batched decode using Triton PagedAttention kernel.

        Instead of gathering K,V into contiguous tensors per-request,
        we pass the block tables directly to the kernel.
        """
        w = self.weights
        n_heads = self.n_heads
        d_model = self.d_model
        d_head = self.d_head
        B = len(reqs)

        # Gather token ids and positions
        token_ids = [req.output_tokens[-1] for req in reqs]
        positions = [req.num_tokens - 1 for req in reqs]

        # Embed: (B, 1, 768)
        token_t = torch.tensor(token_ids, device=self.device).unsqueeze(1)
        pos_t = torch.tensor(positions, device=self.device)
        x = w["wte"][token_t] + w["wpe"][pos_t].unsqueeze(1)

        # Build block tables tensor and seq_lens for Triton
        max_blocks_per_seq = max(len(req.block_table_ids) for req in reqs)
        block_tables = torch.zeros(B, max_blocks_per_seq, dtype=torch.int32, device=self.device)
        seq_lens = torch.tensor([pos + 1 for pos in positions], dtype=torch.int32, device=self.device)

        for i, req in enumerate(reqs):
            for j, bid in enumerate(req.block_table_ids):
                block_tables[i, j] = bid

        # Write positions for cache
        block_idxs = [p // self.block_size for p in positions]
        slots = [p % self.block_size for p in positions]
        phys_blocks = [req.block_table_ids[block_idxs[i]] for i, req in enumerate(reqs)]

        for layer in range(self.n_layers):
            b = f"blocks.{layer}"

            ln1 = F.layer_norm(x, (d_model,), w[f"{b}.ln1.weight"], w[f"{b}.ln1.bias"])
            qkv = ln1 @ w[f"{b}.attn.c_attn.weight"] + w[f"{b}.attn.c_attn.bias"]
            q, k_new, v_new = qkv.split(d_model, dim=-1)  # each (B, 1, 768)

            # Write new K,V to cache for each request
            for i in range(B):
                k_heads = k_new[i].view(n_heads, d_head)
                v_heads = v_new[i].view(n_heads, d_head)
                self.kv_cache.write(layer, phys_blocks[i], slots[i], k_heads, v_heads)

            # Reshape Q: (B, n_heads, 1, d_head)
            q = q.view(B, 1, n_heads, d_head).transpose(1, 2)

            # === TRITON KERNEL: fused gather + attention ===
            out = paged_attention_triton(
                q,
                self.kv_cache.k_cache,
                self.kv_cache.v_cache,
                block_tables,
                seq_lens,
                layer=layer,
            )
            # out: (B, n_heads, 1, d_head)

            out = out.transpose(1, 2).contiguous().view(B, 1, d_model)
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
        return torch.argmax(logits[:, -1, :], dim=-1).tolist()

    def step(self) -> list[SequenceRequest]:
        finished = self.scheduler.free_finished()
        sched_output = self.scheduler.schedule()

        # Prefill
        for req in sched_output.prefill_requests:
            next_token = None
            for pos, token_id in enumerate(req.prompt_tokens):
                next_token = self._forward_one_token(token_id, pos, req.block_table_ids)
            req.output_tokens.append(next_token)

        # Decode with Triton kernel
        decode_reqs = []
        for req in sched_output.decode_requests:
            pos = req.num_tokens - 1
            block_idx = pos // self.block_size
            if block_idx >= len(req.block_table_ids):
                if self.scheduler.num_free_blocks > 0:
                    block_id = self.scheduler.allocate_block()
                    req.block_table_ids.append(block_id)
                else:
                    continue
            decode_reqs.append(req)

        if decode_reqs:
            next_tokens = self._batched_decode_triton(decode_reqs)
            for req, next_token in zip(decode_reqs, next_tokens):
                req.output_tokens.append(next_token)

        return finished

    def run_to_completion(self) -> list[SequenceRequest]:
        finished = []
        while self.scheduler.has_pending_work:
            newly_done = self.step()
            finished.extend(newly_done)
        return finished


def benchmark(weights: dict, tokenizer, device: str) -> dict:
    """Benchmark for the run_all harness."""
    import time

    engine = TritonLLMEngine(weights, device=device)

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
        "phase": "phase5_triton",
        "num_requests": len(prompts),
        "total_output_tokens": total_tokens,
        "elapsed_s": round(elapsed, 4),
        "tok_per_sec": round(total_tokens / elapsed, 1),
        "requests_per_sec": round(len(prompts) / elapsed, 2),
    }
