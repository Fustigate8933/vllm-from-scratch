"""
Phase 2: KV Cache — prefill/decode split.

Key insight: K and V for past positions never change.
Cache them, only compute the new token's K/V each step.

Prefill: process full prompt, build initial KV cache.
Decode: process one token at a time, append to cache.
"""

import torch
import torch.nn.functional as F
from models.gpt2_loader import load_gpt2_weights


def prefill(tokens: torch.Tensor, weights: dict) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """
    Process the full prompt and return logits + KV cache.

    Args:
        tokens: (1, T) prompt token ids
        weights: model weights dict

    Returns:
        logits: (1, T, vocab_size)
        kv_cache: list of (K, V) per layer
                  each K, V is (1, n_heads, T, d_head)

    TODO (you implement):
        Same as gpt2_forward, BUT:
        - After computing K and V for each layer, store them
 It would take the first 12 × T × 64 elements It would take the first 12 × T × 64 elements      - Return the full kv_cache alongside logits

    This is basically your Phase 1 forward pass with one addition:
    save K, V at each layer into a list.
    """
    B, T = tokens.shape
    n_heads = weights["n_heads"]
    d_model = weights["d_model"]
    d_head = d_model // n_heads

    x = weights["wte"][tokens] + weights["wpe"][:T]
    kv_cache = []

    for i in range(weights["n_layers"]):
        b = f"blocks.{i}"

        ln1 = F.layer_norm(x, (d_model,), weights[f"{b}.ln1.weight"], weights[f"{b}.ln1.bias"])

        qkv = ln1 @ weights[f"{b}.attn.c_attn.weight"] + weights[f"{b}.attn.c_attn.bias"]  # (B, T, 2304)
        q, k, v = qkv.split(d_model, dim=-1)  # each (B, T, 768)

        # Reshape into heads: (B, n_heads, T, d_head)
        q = q.view(B, T, n_heads, d_head).transpose(1, 2)
        k = k.view(B, T, n_heads, d_head).transpose(1, 2)
        v = v.view(B, T, n_heads, d_head).transpose(1, 2)

        kv_cache.append((k, v))

        attn = q @ k.transpose(-2, -1) / (d_head ** 0.5)  # (B, n_heads, T, T)
        causal_mask = torch.triu(torch.ones(T, T, device=tokens.device), diagonal=1).bool()
        attn = attn.masked_fill(causal_mask, float("-inf"))
        attn = F.softmax(attn, dim=-1)
        out = attn @ v  # (B, n_heads, T, d_head)

        out = out.transpose(1, 2).contiguous().view(B, T, d_model)  # (B, T, 768)
        out = out @ weights[f"{b}.attn.c_proj.weight"] + weights[f"{b}.attn.c_proj.bias"]

        x = x + out

        ln2 = F.layer_norm(x, (d_model,), weights[f"{b}.ln2.weight"], weights[f"{b}.ln2.bias"])

        h = ln2 @ weights[f"{b}.mlp.c_fc.weight"] + weights[f"{b}.mlp.c_fc.bias"]  # (B, T, 3072)
        h = F.gelu(h, approximate="tanh")  # GPT-2 uses tanh-approximated GELU
        h = h @ weights[f"{b}.mlp.c_proj.weight"] + weights[f"{b}.mlp.c_proj.bias"]  # (B, T, 768)

        x = x + h

    x = F.layer_norm(x, (d_model,), weights["ln_f.weight"], weights["ln_f.bias"])

    logits = x @ weights["wte"].T  # (B, T, 50257)

    return logits, kv_cache



def decode_one(
    token: torch.Tensor,
    pos: int,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]],
    weights: dict,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """
    Process a SINGLE new token using cached K/V from all previous positions.

    Args:
        token: (1, 1) the new token id
        pos: position index of this token in the sequence
        kv_cache: list of (K, V) per layer from previous steps
                  each K, V is (1, n_heads, pos, d_head)
        weights: model weights dict

    Returns:
        logits: (1, 1, vocab_size) — logits for just this one position
        kv_cache: updated cache with new K/V appended

    TODO (you implement):
        For each layer:
        1. Embed the single token (wte + wpe at position `pos`)
        2. LayerNorm, compute Q, K_new, V_new for THIS token only
        3. Append K_new, V_new to the cached K, V:
              K_full = cat(K_cached, K_new, dim=2)  # seq dim
              V_full = cat(V_cached, V_new, dim=2)
        4. Attention: Q (1,n_heads,1,d_head) attends over K_full (1,n_heads,pos+1,d_head)
           - No causal mask needed! Q is only 1 position, attending to all past = valid
        5. Output projection, residual, MLP, residual (same as before)
        6. Store updated (K_full, V_full) in the new cache

    Key difference from Phase 1:
        - x is (1, 1, 768) — one token, not the full sequence
        - Q is (1, n_heads, 1, d_head) — one query
        - K, V come from cache — you don't recompute them

    This is O(1) per token (fixed work regardless of sequence length).
    """
    n_heads = weights["n_heads"]
    d_model = weights["d_model"]
    d_head = d_model // n_heads

    x = weights["wte"][token] + weights["wpe"][pos:pos+1]  # (1, 1, 768)

    for i in range(weights["n_layers"]):
        b = f"blocks.{i}"

        ln1 = F.layer_norm(x, (d_model,), weights[f"{b}.ln1.weight"], weights[f"{b}.ln1.bias"])

        qkv = ln1 @ weights[f"{b}.attn.c_attn.weight"] + weights[f"{b}.attn.c_attn.bias"]
        q, k_new, v_new = qkv.split(d_model, dim=-1)

        # Reshape into heads
        q = q.view(1, 1, n_heads, d_head).transpose(1, 2)      # (1, n_heads, 1, d_head)
        k_new = k_new.view(1, 1, n_heads, d_head).transpose(1, 2)
        v_new = v_new.view(1, 1, n_heads, d_head).transpose(1, 2)

        # Append to cache
        k_full = torch.cat([kv_cache[i][0], k_new], dim=2)  # (1, n_heads, pos+1, d_head)
        v_full = torch.cat([kv_cache[i][1], v_new], dim=2)
        kv_cache[i] = (k_full, v_full)

        # Attend over full history
        attn = q @ k_full.transpose(-2, -1) / (d_head ** 0.5)  # (1, n_heads, 1, pos+1)
        attn = F.softmax(attn, dim=-1)
        out = attn @ v_full  # (1, n_heads, 1, d_head)

        out = out.transpose(1, 2).contiguous().view(1, 1, d_model)
        out = out @ weights[f"{b}.attn.c_proj.weight"] + weights[f"{b}.attn.c_proj.bias"]

        x = x + out

        ln2 = F.layer_norm(x, (d_model,), weights[f"{b}.ln2.weight"], weights[f"{b}.ln2.bias"])

        h = ln2 @ weights[f"{b}.mlp.c_fc.weight"] + weights[f"{b}.mlp.c_fc.bias"]
        h = F.gelu(h, approximate="tanh")
        h = h @ weights[f"{b}.mlp.c_proj.weight"] + weights[f"{b}.mlp.c_proj.bias"]

        x = x + h

    x = F.layer_norm(x, (d_model,), weights["ln_f.weight"], weights["ln_f.bias"])

    logits = x @ weights["wte"].T  # (1, 1, 50257)

    return logits, kv_cache


def generate(prompt_tokens: torch.Tensor, weights: dict, max_new_tokens: int = 50) -> list[int]:
    """
    Generate with KV cache: prefill once, then decode one token at a time.

    TODO (you implement):
        1. Run prefill() on prompt_tokens → logits, kv_cache
        2. Get first new token from logits[:, -1, :]
        3. Loop:
           a. Run decode_one(new_token, position, kv_cache) → logits, kv_cache
           b. Argmax logits[:, -1, :] for next token
           c. Break on EOS (50256)
        4. Return full sequence
    """
    logits, kv_cache = prefill(prompt_tokens, weights)
    next_id = torch.argmax(logits[0, -1, :]).item()
    tokens = prompt_tokens[0].tolist() + [next_id]

    for i in range(max_new_tokens - 1):
        if next_id == 50256:
            break
        pos = len(tokens) - 1  # position of the token we just appended
        token_tensor = torch.tensor([[next_id]], device=prompt_tokens.device)
        logits, kv_cache = decode_one(token_tensor, pos, kv_cache, weights)
        next_id = torch.argmax(logits[0, -1, :]).item()
        tokens.append(next_id)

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
    print(f"Speed: {tokens_generated / elapsed:.1f} tok/s (with KV cache)")
    print(f"\nCompare to Phase 1 naive baseline: 191.2 tok/s")
