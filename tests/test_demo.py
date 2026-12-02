"""Tests for the local W1 demo API payload."""

import unittest

from demo.app import build_generation


class TestDemo(unittest.TestCase):
    def test_generation_payload_is_valid(self):
        payload = build_generation(
            {"first": "B", "strategy": "fixed", "temperature": 0.8, "seed": 2026}
        )
        self.assertEqual(payload["first"], "B")
        self.assertEqual(len(payload["poem"]), 4)
        self.assertTrue(payload["valid"])
        self.assertEqual(payload["line_retries"], [0, 0, 0, 0])
        self.assertGreaterEqual(payload["masked_prob"], 0.0)
        self.assertLessEqual(payload["masked_prob"], 1.0)

    def test_invalid_format_is_rejected(self):
        with self.assertRaises(ValueError):
            build_generation({"first": "E"})

    def test_sample_strategy_payload(self):
        payload = build_generation(
            {"strategy": "sample", "temperature": 0.8, "seed": 2026}
        )
        self.assertEqual(payload["strategy"], "sample")
        self.assertTrue(payload["valid"])

    def test_search_strategy_payload(self):
        payload = build_generation(
            {
                "strategy": "search",
                "first": "C",
                "rhyme_groups": 1,
                "temperature": 0.8,
                "seed": 2027,
            }
        )
        self.assertEqual(payload["strategy"], "search")
        self.assertEqual(payload["first"], "C")
        self.assertEqual(payload["candidate_count"], 1)
        self.assertTrue(payload["valid"])


if __name__ == "__main__":
    unittest.main()
