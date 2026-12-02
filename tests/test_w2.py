"""W2 integration tests: batch logits, masking safety, and checkpoints."""

import importlib.util
import json
import math
import tempfile
import unittest
from pathlib import Path

from decoding.decode import RandomLogitsModel, SmokeTokenizer, generate, load_checkpoint
from decoding.mask import mask_logits
from decoding.state import DecodeError
from prosody import check


class BatchLogitsModel:
    """Mimic A's ``logits_at`` output shape: (1, vocab)."""

    def __init__(self, vocab_size: int):
        self.inner = RandomLogitsModel(vocab_size, seed=2026)

    def logits_at(self, idx):
        return [self.inner.logits_at(idx)]


class LeakyTokenizer:
    """Mimic CharTokenizer's unknown-character fallback to ``<unk>``."""

    vocab_size = 2
    itos = ["<unk>", "春"]

    def id_of(self, ch):
        return 1 if ch == "春" else 0

    def char_of(self, token_id):
        return self.itos[int(token_id)]


class TestW2Integration(unittest.TestCase):
    def test_batch_logits_generate_stably(self):
        tokenizer = SmokeTokenizer()
        model = BatchLogitsModel(tokenizer.vocab_size)
        results = [
            generate(model, tokenizer, first="ABCD"[i % 4], seed=7000 + i)
            for i in range(24)
        ]
        self.assertEqual(len(results), 24)
        for result in results:
            self.assertTrue(check(result.poem, result.template).ok)
            self.assertEqual(len(result.masked_prob), 20)
            self.assertTrue(all(0.0 <= value <= 1.0 for value in result.masked_prob))
            self.assertTrue(all(math.isfinite(value) for value in result.per_char_logprob))

    def test_unknown_character_cannot_leak_unk_token(self):
        with self.assertRaises(DecodeError):
            mask_logits([0.0, 1.0], {"白"}, LeakyTokenizer())

    @unittest.skipUnless(importlib.util.find_spec("torch"), "PyTorch 未安装")
    def test_a_checkpoint_loader(self):
        import torch
        from model.gpt import GPT

        itos = ["<unk>", "春", "秋", "，", "。", "\n"]
        meta = {"vocab_size": len(itos), "itos": itos}
        model = GPT(
            vocab_size=len(itos),
            block_size=8,
            n_layer=1,
            n_head=1,
            n_embd=8,
        )
        checkpoint = {
            "model_args": model.config_dict(),
            "state_dict": model.state_dict(),
            "iter": 0,
            "best_val_loss": 0.0,
        }

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            out_dir = root / "out"
            processed_dir = root / "data" / "processed"
            out_dir.mkdir()
            processed_dir.mkdir(parents=True)
            ckpt_path = out_dir / "ckpt.pt"
            meta_path = processed_dir / "meta.json"
            torch.save(checkpoint, ckpt_path)
            meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

            wrapped, tokenizer = load_checkpoint(ckpt_path, device="cpu")
            self.assertEqual(tokenizer.vocab_size, len(itos))
            self.assertEqual(wrapped.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
