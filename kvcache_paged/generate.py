"""
Phase 3: PagedAttention — block-based KV cache management.

Instead of contiguous per-request KV tensors, we manage a global pool
of fixed-size blocks. Each request maps logical blocks → physical blocks.

This eliminates memory fragmentation and enables efficient multi-request serving.
"""

import torch
import torch.nn.functional as F
from models.gpt2_loader import load_gpt2_weights


# --- Block Allocator ---

class BlockAllocator:
    """Manages a free list of physical block indices."""

    def __init__(self, num_blocks: int):
        self.free_list = list(range(num_blocks))

    def allocate(self) -> int:
        if not self.free_list:
            raise RuntimeError("No free blocks available")
        return self.free_list.pop()

    def free(self, block_id: int):
        self.free_list.append(block_id)

    @property
    def num_free(self) -> int:
        return len(self.free_list)


# --- Block Table ---

class BlockTable:
    """Per-sequence logical→physical block mapping."""

    def __init__(self, block_size: int):
        self.block_size = block_size
        self._blocks: list[int] = []

    def append(self, block_id: int):
        self._blocks.append(block_id)

    def __getitem__(self, logical_idx: int) -> int:
        return self._blocks[logical_idx]

    def __len__(self) -> int:
        return len(self._blocks)

    @property
    def physical_blocks(self) -> list[int]:
        return list(self._blocks)


# --- Paged KV Cache ---

class PagedKVCache:
    """
    Global KV cache stored as a block pool.
    
    Physical layout:
        k_cache: (n_layers, num_blocks, block_size, n_heads, d_head)
        v_cache: (n_layers, num_blocks, block_size, n_heads, d_head)
    """

    def __init__(self, num_blocks: int, block_size: int, n_layers: int, n_heads: int, d_head: int, device: str | None = None):
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.block_size = block_size
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_head = d_head
        self.device = device
        self.allocator = BlockAllocator(num_blocks)

        self.k_cache = torch.zeros(n_layers, num_blocks, block_size, n_heads, d_head, device=device)
        self.v_cache = torch.zeros(n_layers, num_blocks, block_size, n_heads, d_head, device=device)

    def allocate_block(self) -> int:
        return self.allocator.allocate()

    def free_blocks(self, block_ids: list[int]):
        for bid in block_ids:
            self.allocator.free(bid)

    def write(self, layer: int, block_id: int, slot: int, k: torch.Tensor, v: torch.Tensor):
        """Write one token's K,V. k,v shape: (n_heads, d_head)"""
        self.k_cache[layer, block_id, slot] = k
        self.v_cache[layer, block_id, slot] = v

    def read(self, layer: int, block_table: BlockTable, seq_len: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Gather K,V for a sequence. Returns (1, n_heads, seq_len, d_head) each."""
        k_parts = []
        v_parts = []
        remaining = seq_len

        for logical_idx in range(len(block_table)):
            phys_id = block_table[logical_idx]
            tokens_in_block = min(self.block_size, remaining)

            k_parts.append(self.k_cache[layer, phys_id, :tokens_in_block])  # (tokens_in_block, n_heads, d_head)
            v_parts.append(self.v_cache[layer, phys_id, :tokens_in_block])
            remaining -= tokens_in_block

        k = torch.cat(k_parts, dim=0)  # (seq_len, n_heads, d_head)
        v = torch.cat(v_parts, dim=0)

        # Reshape to (1, n_heads, seq_len, d_head)
        k = k.permute(1, 0, 2).unsqueeze(0)
        v = v.permute(1, 0, 2).unsqueeze(0)
        return k, v


# --- Paged Attention Forward ---

def paged_decode_one(
    token: torch.Tensor,
    pos: int,
    block_table: BlockTable,
    kv_cache: PagedKVCache,
    weights: dict,
) -> torch.Tensor:
    """
    Decode one token using paged KV cache.
    Same attention math as Phase 2 — only storage differs.
    """
    n_heads = weights["n_heads"]
    d_model = weights["d_model"]
    d_head = d_model // n_heads
    block_size = kv_cache.block_size

    # Allocate a new block if we're at the start of one
    logical_block = pos // block_size
    slot = pos % block_size
    if slot == 0:
        new_block = kv_cache.allocate_block()
        block_table.append(new_block)

    # Embedding
    x = weights["wte"][token] + weights["wpe"][pos:pos+1]  # (1, 1, 768)

    for layer in range(weights["n_layers"]):
        b = f"blocks.{layer}"

        # Attention
        ln1 = F.layer_norm(x, (d_model,), weights[f"{b}.ln1.weight"], weights[f"{b}.ln1.bias"])
        qkv = ln1 @ weights[f"{b}.attn.c_attn.weight"] + weights[f"{b}.attn.c_attn.bias"]
        q, k_new, v_new = qkv.split(d_model, dim=-1)

        # Reshape new K,V into heads and write to cache
        k_heads = k_new.view(n_heads, d_head)  # (n_heads, d_head)
        v_heads = v_new.view(n_heads, d_head)
        kv_cache.write(layer, block_table[logical_block], slot, k_heads, v_heads)

        # Read full K,V history from scattered blocks
        k_full, v_full = kv_cache.read(layer, block_table, pos + 1)  # (1, n_heads, seq_len, d_head)

        # Attention
        q = q.view(1, 1, n_heads, d_head).transpose(1, 2)  # (1, n_heads, 1, d_head)
        attn = q @ k_full.transpose(-2, -1) / (d_head ** 0.5)  # (1, n_heads, 1, seq_len)
        attn = F.softmax(attn, dim=-1)
        out = attn @ v_full  # (1, n_heads, 1, d_head)

        out = out.transpose(1, 2).contiguous().view(1, 1, d_model)
        out = out @ weights[f"{b}.attn.c_proj.weight"] + weights[f"{b}.attn.c_proj.bias"]
        x = x + out

        # MLP
        ln2 = F.layer_norm(x, (d_model,), weights[f"{b}.ln2.weight"], weights[f"{b}.ln2.bias"])
        h = ln2 @ weights[f"{b}.mlp.c_fc.weight"] + weights[f"{b}.mlp.c_fc.bias"]
        h = F.gelu(h, approximate="tanh")
        h = h @ weights[f"{b}.mlp.c_proj.weight"] + weights[f"{b}.mlp.c_proj.bias"]
        x = x + h

    x = F.layer_norm(x, (d_model,), weights["ln_f.weight"], weights["ln_f.bias"])
    logits = x @ weights["wte"].T
    return logits


# --- Generation ---

def generate(prompt_tokens: torch.Tensor, weights: dict, max_new_tokens: int = 50,
             block_size: int = 16, num_blocks: int = 64) -> list[int]:
    """Generate with PagedAttention."""
    n_heads = weights["n_heads"]
    d_model = weights["d_model"]
    d_head = d_model // n_heads

    kv_cache = PagedKVCache(num_blocks, block_size, weights["n_layers"], n_heads, d_head, device=prompt_tokens.device)
    block_table = BlockTable(block_size)

    # Prefill: process each prompt token one at a time through paged decode
    prompt_len = prompt_tokens.shape[1]
    for pos in range(prompt_len):
        token = prompt_tokens[:, pos:pos+1]  # (1, 1)
        logits = paged_decode_one(token, pos, block_table, kv_cache, weights)

    # First generated token
    next_id = torch.argmax(logits[0, -1, :]).item()
    tokens = prompt_tokens[0].tolist() + [next_id]

    # Decode loop
    for _ in range(max_new_tokens - 1):
        if next_id == 50256:
            break
        pos = len(tokens) - 1
        token = torch.tensor([[next_id]], device=prompt_tokens.device)
        logits = paged_decode_one(token, pos, block_table, kv_cache, weights)
        next_id = torch.argmax(logits[0, -1, :]).item()
        tokens.append(next_id)

    # Free blocks
    kv_cache.free_blocks(block_table.physical_blocks)
    return tokens


if __name__ == "__main__":
    import time
    from transformers import GPT2Tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    print("Loading GPT-2 weights...")
    weights = load_gpt2_weights(device=device)

    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    prompt = "The meaning of life is"
    tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)

    print(f"Prompt: {prompt}")
    print("Generating...")

    start = time.perf_counter()
    output_ids = generate(tokens, weights, max_new_tokens=50)
    elapsed = time.perf_counter() - start

    output_text = tokenizer.decode(output_ids)
    tokens_generated = len(output_ids) - tokens.shape[1]

    print(f"Output: {output_text}")
    print(f"Generated {tokens_generated} tokens in {elapsed:.2f}s")
    print(f"Speed: {tokens_generated / elapsed:.1f} tok/s (paged attention)")
    print("\nRun `python -m naive.generate` on the same machine for the phase 1 baseline.")
    print("Note: paging adds overhead for 1 request. The win is multi-request memory efficiency.")
