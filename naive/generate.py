"""
Phase 1: Naive autoregressive generation with manual forward pass.

No model.generate(), no KV cache. Raw transformer computation.
You'll see why KV cache matters when this is painfully slow.
"""

import torch
import torch.nn.functional as F
from models.gpt2_loader import load_gpt2_weights


def gpt2_forward(tokens: torch.Tensor, weights: dict) -> torch.Tensor:
    """
    Full GPT-2 forward pass. Returns logits for ALL positions.

    Args:
        tokens: (batch_size, seq_len) input token ids
        weights: dict of model weights from load_gpt2_weights()

    Returns:
        logits: (batch_size, seq_len, vocab_size)

    Per block this is: layer norm, causal multi-head self-attention, residual,
    layer norm, MLP, residual. GPT-2 uses pre-norm blocks (the norms sit before
    attention and MLP, not after) and computes Q, K, V from one fused `c_attn`
    projection. For GPT-2 small: n_heads=12, d_model=768, d_head=64.
    """

    B, T = tokens.shape
    n_heads = weights["n_heads"]
    d_model = weights["d_model"]
    d_head = d_model // n_heads  # 64

    x = weights["wte"][tokens] + weights["wpe"][:T]  # (B, T, 768)

    for i in range(weights["n_layers"]):
        b = f"blocks.{i}"

        ln1 = F.layer_norm(x, (d_model,), weights[f"{b}.ln1.weight"], weights[f"{b}.ln1.bias"])

        qkv = ln1 @ weights[f"{b}.attn.c_attn.weight"] + weights[f"{b}.attn.c_attn.bias"]  # (B, T, 2304)
        q, k, v = qkv.split(d_model, dim=-1)  # each (B, T, 768)
        q = q.view(B, T, n_heads, d_head).transpose(1, 2)
        k = k.view(B, T, n_heads, d_head).transpose(1, 2)
        v = v.view(B, T, n_heads, d_head).transpose(1, 2)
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

    return logits


def generate(prompt_tokens: torch.Tensor, weights: dict, max_new_tokens: int = 50) -> list[int]:
    """
    Naive autoregressive generation. Runs FULL forward pass every step.

    Every step runs a full forward pass over the whole sequence so far and keeps
    only the last position's logits. Step N therefore does O(N) attention work,
    making generation O(N²) overall — the waste that the KV cache in
    `kvcache/generate.py` removes.
    """

    tokens = prompt_tokens  # already (1, T) from caller
    for _ in range(max_new_tokens):
        logits = gpt2_forward(tokens, weights)
        next_id = torch.argmax(logits[0, -1, :]).item()
        if next_id == 50256:  # EOS
            break
        tokens = torch.cat([tokens, torch.tensor([[next_id]], device=tokens.device)], dim=1)
    return tokens[0].tolist()


if __name__ == "__main__":
    import time
    from transformers import GPT2Tokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Using device: {device}")

    # Load model
    print("Loading GPT-2 weights...")
    weights = load_gpt2_weights(device=device)

    # Tokenize prompt
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    prompt = "The meaning of life is"
    tokens = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # Generate
    print(f"Prompt: {prompt}")
    print("Generating...")

    start = time.perf_counter()
    output_ids = generate(tokens, weights, max_new_tokens=50)
    elapsed = time.perf_counter() - start

    output_text = tokenizer.decode(output_ids)
    tokens_generated = len(output_ids) - tokens.shape[1]

    print(f"Output: {output_text}")
    print(f"Generated {tokens_generated} tokens in {elapsed:.2f}s")
    print(f"Speed: {tokens_generated / elapsed:.1f} tok/s (naive baseline)")
