"""W3 strategy tests for corpus-frequency sampling and likelihood search."""

import random
import unittest

from decoding.decode import (
    SAMPLE_FORMAT_WEIGHTS,
    RandomLogitsModel,
    SmokeTokenizer,
    _choose_sample_first,
    generate,
)
from prosody import check, top_groups


class TestW3Strategies(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = SmokeTokenizer()
        cls.model = RandomLogitsModel(cls.tokenizer.vocab_size, seed=3100)

    def test_sample_weight_draws_expected_formats(self):
        rng = random.Random(2026)
        draws = [_choose_sample_first(rng) for _ in range(5000)]
        counts = {name: draws.count(name) for name in SAMPLE_FORMAT_WEIGHTS}
        self.assertEqual(max(counts, key=counts.get), "A")
        self.assertGreater(counts["A"], counts["C"])
        self.assertGreater(counts["C"], counts["D"])
        self.assertGreater(counts["D"], counts["B"])

    def test_sample_strategy_runs_end_to_end(self):
        result = generate(
            self.model,
            self.tokenizer,
            strategy="sample",
            temperature=0.8,
            seed=2026,
        )
        self.assertEqual(result.strategy, "sample")
        self.assertIn(result.template.first, "ABCD")
        self.assertTrue(check(result.poem, result.template).ok)
        self.assertEqual(len(result.per_char_logprob), 20)
        self.assertEqual(len(result.masked_prob), 20)

    def test_search_strategy_covers_formats_and_rhymes(self):
        result = generate(
            self.model,
            self.tokenizer,
            strategy="search",
            temperature=0.8,
            seed=2027,
            rhyme_groups=2,
        )
        self.assertEqual(result.strategy, "search")
        self.assertEqual(result.candidate_count, 8)
        self.assertIn(result.template.first, "ABCD")
        self.assertIn(result.rhyme_group, top_groups(2))
        self.assertTrue(check(result.poem, result.template).ok)
        self.assertEqual(result.line_retries, [0, 0, 0, 0])

    def test_search_can_be_restricted_to_one_format(self):
        result = generate(
            self.model,
            self.tokenizer,
            first="C",
            strategy="search",
            seed=2028,
            rhyme_groups=1,
        )
        self.assertEqual(result.template.first, "C")
        self.assertEqual(result.candidate_count, 1)


if __name__ == "__main__":
    unittest.main()
