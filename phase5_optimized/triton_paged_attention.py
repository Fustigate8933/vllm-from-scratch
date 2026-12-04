"""
Phase 5: Triton-fused PagedAttention kernel (vectorized).

Key insight: process BLOCK_KV tokens at a time using vector ops,
not one token at a time in a scalar loop.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def paged_attention_kernel(
    out_ptr,
    q_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    seq_lens_ptr,
    scale,
    layer: tl.constexpr,
    n_heads: tl.constexpr,
    d_head: tl.constexpr,
    block_size: tl.constexpr,
    max_blocks_per_seq: tl.constexpr,
    stride_cache_layer: tl.constexpr,
    stride_cache_block: tl.constexpr,
    stride_cache_token: tl.constexpr,
    stride_cache_head: tl.constexpr,
    stride_cache_dim: tl.constexpr,
    BLOCK_D: tl.constexpr,   # Must equal d_head (power of 2)
    BLOCK_KV: tl.constexpr,  # Tokens to process per iteration (e.g., 16)
):
    """
    Each program handles one (batch_idx, head_idx).
    Processes BLOCK_KV tokens at a time for vectorized throughput.
    Uses online softmax for numerical stability.
    """
    batch_idx = tl.program_id(0)
    head_idx = tl.program_id(1)

    seq_len = tl.load(seq_lens_ptr + batch_idx)

    # Load Q: (BLOCK_D,)
    q_offset = batch_idx * n_heads * d_head + head_idx * d_head
    d_range = tl.arange(0, BLOCK_D)
    q = tl.load(q_ptr + q_offset + d_range)  # (BLOCK_D,)

    # Online softmax state
    m_prev = -1e9 + tl.zeros([1], dtype=tl.float32)
    l_prev = tl.zeros([1], dtype=tl.float32)
    acc = tl.zeros([BLOCK_D], dtype=tl.float32)

    # Iterate over KV cache blocks
    for block_start in range(0, max_blocks_per_seq * block_size, BLOCK_KV):
        # Which tokens in this chunk
        token_offsets = block_start + tl.arange(0, BLOCK_KV)  # (BLOCK_KV,)
        mask = token_offsets < seq_len  # (BLOCK_KV,)

        # Compute block table lookups for each token
        logical_block_indices = token_offsets // block_size
        slots = token_offsets % block_size

        # Load physical blocks (one per token in chunk — may be same block)
        phys_blocks = tl.load(
            block_tables_ptr + batch_idx * max_blocks_per_seq + logical_block_indices,
            mask=mask, other=0
        )  # (BLOCK_KV,)

        # Compute K addresses: for each token in chunk, load d_head values
        # K shape in cache: (n_layers, num_blocks, block_size, n_heads, d_head)
        k_base = (
            layer * stride_cache_layer
            + phys_blocks * stride_cache_block
            + slots * stride_cache_token
            + head_idx * stride_cache_head
        )  # (BLOCK_KV,) — base offset for each token

        # Load K block: (BLOCK_KV, BLOCK_D)
        k_offsets = k_base[:, None] + d_range[None, :] * stride_cache_dim  # (BLOCK_KV, BLOCK_D)
        k = tl.load(k_cache_ptr + k_offsets, mask=mask[:, None], other=0.0)  # (BLOCK_KV, BLOCK_D)

        # Compute scores: Q dot each K vector
        scores = tl.sum(q[None, :] * k, axis=1) * scale  # (BLOCK_KV,)
        scores = tl.where(mask, scores, -1e9)

        # Online softmax over this chunk
        m_chunk = tl.max(scores, axis=0)  # scalar
        m_new = tl.maximum(m_prev, m_chunk)

        # Correction for old accumulator
        correction = tl.exp(m_prev - m_new)
        # Weights for this chunk
        p = tl.exp(scores - m_new)  # (BLOCK_KV,)

        l_prev = l_prev * correction + tl.sum(p, axis=0)
        acc = acc * correction

        # Load V block: (BLOCK_KV, BLOCK_D)
        v_base = (
            layer * stride_cache_layer
            + phys_blocks * stride_cache_block
            + slots * stride_cache_token
            + head_idx * stride_cache_head
        )
        v_offsets = v_base[:, None] + d_range[None, :] * stride_cache_dim
        v = tl.load(v_cache_ptr + v_offsets, mask=mask[:, None], other=0.0)  # (BLOCK_KV, BLOCK_D)

        # Weighted sum: p (BLOCK_KV,) @ v (BLOCK_KV, BLOCK_D) → (BLOCK_D,)
        acc += tl.sum(p[:, None] * v, axis=0)

        m_prev = m_new

    # Normalize
    acc = acc / l_prev

    # Store output
    out_offset = batch_idx * n_heads * d_head + head_idx * d_head
    tl.store(out_ptr + out_offset + d_range, acc)


def paged_attention_triton(
    q: torch.Tensor,            # (batch, n_heads, 1, d_head)
    k_cache: torch.Tensor,      # (n_layers, num_blocks, block_size, n_heads, d_head)
    v_cache: torch.Tensor,
    block_tables: torch.Tensor, # (batch, max_blocks_per_seq) int32
    seq_lens: torch.Tensor,     # (batch,) int32
    layer: int,
) -> torch.Tensor:
    """Launch Triton PagedAttention. Returns (batch, n_heads, 1, d_head)."""
    batch_size, n_heads, _, d_head = q.shape
    block_size = k_cache.shape[2]
    max_blocks_per_seq = block_tables.shape[1]

    q_flat = q.squeeze(2).contiguous()  # (batch, n_heads, d_head)
    out = torch.zeros_like(q_flat)

    scale = 1.0 / (d_head ** 0.5)

    grid = (batch_size, n_heads)

    # BLOCK_KV should equal block_size for aligned access
    BLOCK_KV = block_size

    paged_attention_kernel[grid](
        out, q_flat,
        k_cache, v_cache,
        block_tables, seq_lens,
        scale,
        layer=layer,
        n_heads=n_heads,
        d_head=d_head,
        block_size=block_size,
        max_blocks_per_seq=max_blocks_per_seq,
        stride_cache_layer=k_cache.stride(0),
        stride_cache_block=k_cache.stride(1),
        stride_cache_token=k_cache.stride(2),
        stride_cache_head=k_cache.stride(3),
        stride_cache_dim=k_cache.stride(4),
        BLOCK_D=d_head,
        BLOCK_KV=BLOCK_KV,
    )

    return out.unsqueeze(2)
