"""Correctness test: compare the naive forward pass against HuggingFace.

Quarantined by default: it downloads GPT-2 (~500 MB) and needs enough memory to
hold both our weights dict and the HF model. Run it either way with

    RUN_DOWNLOAD_TESTS=1 python -m pytest tests/test_phase1.py
    RUN_DOWNLOAD_TESTS=1 python tests/test_phase1.py
"""

import os
import unittest


@unittest.skipUnless(
    os.environ.get("RUN_DOWNLOAD_TESTS") == "1",
    "downloads GPT-2 (~500 MB); set RUN_DOWNLOAD_TESTS=1 to run",
)
class TestForwardMatchesHF(unittest.TestCase):
    def test_forward_matches_hf(self):
        import torch
        from transformers import GPT2LMHeadModel, GPT2Tokenizer

        from models.gpt2_loader import load_gpt2_weights
        from naive.generate import gpt2_forward

        device = "cuda" if torch.cuda.is_available() else "cpu"

        # Our implementation
        weights = load_gpt2_weights(device=device)
        tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
        tokens = tokenizer.encode("Hello world", return_tensors="pt").to(device)

        with torch.no_grad():
            our_logits = gpt2_forward(tokens, weights)

        # HuggingFace reference (the checkpoint is already in the HF cache)
        hf_model = GPT2LMHeadModel.from_pretrained("gpt2").to(device)
        hf_model.eval()
        with torch.no_grad():
            hf_logits = hf_model(tokens).logits

        max_diff = (our_logits - hf_logits).abs().max().item()
        print(f"Max logit difference: {max_diff:.6e}")
        self.assertLess(max_diff, 1e-4, f"Logits diverge too much: {max_diff}")


if __name__ == "__main__":
    unittest.main()
