"""W1 tests for constrained decoding and automatic evaluation."""

import unittest

from decoding.decode import RandomLogitsModel, SmokeTokenizer, generate
from decoding.mask import allowed_chars
from decoding.state import DecodeState
from eval.auto_eval import evaluate_results
from prosody import all_templates, build_template, check


class TestDecoding(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = SmokeTokenizer()
        cls.model = RandomLogitsModel(cls.tokenizer.vocab_size, seed=42)

    def test_four_templates_generate_valid_poems(self):
        results = [
            generate(self.model, self.tokenizer, first=first, seed=100 + i)
            for i, first in enumerate("ABCD")
        ]
        self.assertEqual([result.template.first for result in results], list("ABCD"))
        for result in results:
            with self.subTest(first=result.template.first):
                self.assertTrue(check(result.poem, result.template).ok)
                self.assertEqual(len(result.per_char_logprob), 20)
                self.assertEqual(len(result.masked_prob), 20)
                self.assertEqual(result.line_retries, [0, 0, 0, 0])

        summary = evaluate_results(results)
        self.assertEqual(summary["valid_rate"], 1.0)
        self.assertEqual(summary["retry_total"], 0)
        self.assertGreater(summary["distinct_1"], 0.0)

    def test_allowed_characters_follow_template(self):
        template = build_template("A")
        state = DecodeState(template=template)
        allowed = allowed_chars(state, 1)
        self.assertIn("白", allowed)       # 白 is an entering-tone (Z) character.
        self.assertNotIn("春", allowed)    # 春 is level tone (P).

    def test_all_templates_are_available(self):
        self.assertEqual([template.first for template in all_templates()], list("ABCD"))


if __name__ == "__main__":
    unittest.main()
