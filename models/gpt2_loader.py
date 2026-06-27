"""
Model weight loader for GPT-2.

Extracts raw weight tensors from HuggingFace's GPT2LMHeadModel
into a flat dictionary you can use without any HF abstractions.
"""

import torch
from transformers import GPT2LMHeadModel


def load_gpt2_weights(model_name: str = "gpt2", device: str = "cpu") -> dict:
    """
    Load GPT-2 weights into a plain dict.

    Returns dict with keys like:
        - "wte": token embeddings (vocab_size, d_model)
        - "wpe": position embeddings (max_seq_len, d_model)
        - "blocks.{i}.ln1.weight", "blocks.{i}.ln1.bias"
        - "blocks.{i}.attn.c_attn.weight", "blocks.{i}.attn.c_attn.bias"  (fused QKV)
        - "blocks.{i}.attn.c_proj.weight", "blocks.{i}.attn.c_proj.bias"  (output proj)
        - "blocks.{i}.ln2.weight", "blocks.{i}.ln2.bias"
        - "blocks.{i}.mlp.c_fc.weight", "blocks.{i}.mlp.c_fc.bias"
        - "blocks.{i}.mlp.c_proj.weight", "blocks.{i}.mlp.c_proj.bias"
        - "ln_f.weight", "ln_f.bias"  (final layer norm)

    Note: GPT-2 uses Conv1D (transposed) for linear layers.
          c_attn.weight is (d_model, 3*d_model) — already transposed here for you.
    """
    model = GPT2LMHeadModel.from_pretrained(model_name)
    sd = model.state_dict()

    weights = {}

    # Embeddings
    weights["wte"] = sd["transformer.wte.weight"].to(device)           # (50257, 768)
    weights["wpe"] = sd["transformer.wpe.weight"].to(device)           # (1024, 768)

    # Transformer blocks
    n_layers = model.config.n_layer  # 12 for gpt2 small
    weights["n_layers"] = n_layers
    weights["n_heads"] = model.config.n_head    # 12
    weights["d_model"] = model.config.n_embd    # 768

    for i in range(n_layers):
        prefix = f"transformer.h.{i}"
        b = f"blocks.{i}"

        # Layer norms
        weights[f"{b}.ln1.weight"] = sd[f"{prefix}.ln_1.weight"].to(device)
        weights[f"{b}.ln1.bias"] = sd[f"{prefix}.ln_1.bias"].to(device)
        weights[f"{b}.ln2.weight"] = sd[f"{prefix}.ln_2.weight"].to(device)
        weights[f"{b}.ln2.bias"] = sd[f"{prefix}.ln_2.bias"].to(device)

        # Attention (Conv1D stores weights transposed: (in, out))
        # We transpose so you can do x @ weight + bias
        weights[f"{b}.attn.c_attn.weight"] = sd[f"{prefix}.attn.c_attn.weight"].to(device)  # (768, 2304)
        weights[f"{b}.attn.c_attn.bias"] = sd[f"{prefix}.attn.c_attn.bias"].to(device)      # (2304,)
        weights[f"{b}.attn.c_proj.weight"] = sd[f"{prefix}.attn.c_proj.weight"].to(device)   # (768, 768)
        weights[f"{b}.attn.c_proj.bias"] = sd[f"{prefix}.attn.c_proj.bias"].to(device)       # (768,)

        # MLP (also Conv1D)
        weights[f"{b}.mlp.c_fc.weight"] = sd[f"{prefix}.mlp.c_fc.weight"].to(device)        # (768, 3072)
        weights[f"{b}.mlp.c_fc.bias"] = sd[f"{prefix}.mlp.c_fc.bias"].to(device)            # (3072,)
        weights[f"{b}.mlp.c_proj.weight"] = sd[f"{prefix}.mlp.c_proj.weight"].to(device)    # (3072, 768)
        weights[f"{b}.mlp.c_proj.bias"] = sd[f"{prefix}.mlp.c_proj.bias"].to(device)        # (768,)

    # Final layer norm
    weights["ln_f.weight"] = sd["transformer.ln_f.weight"].to(device)
    weights["ln_f.bias"] = sd["transformer.ln_f.bias"].to(device)

    del model, sd
    return weights

weights = load_gpt2_weights(device="cuda")
print(weights.keys())
print(type(weights["blocks.0.ln1.weight"]))
