"""Tests of pinned metrics with synthetic QA examples."""
import os
import unittest
from pathlib import Path

from _fixtures import extension_imports  # noqa: F401
from adaptive_rag_extension.classifier import label_tokens
from adaptive_rag_extension.metrics import score

UPSTREAM = Path(os.environ.get("ADAPTIVE_RAG_UPSTREAM", "upstream/Adaptive-RAG")).resolve()


class TokenizerFixture:
    eos_token_id = 1

    def __call__(self, label, add_special_tokens=True):
        class Tokens:
            input_ids = [ord(label)] + ([1] if add_special_tokens else [])
        return Tokens()


class UpstreamMetricTests(unittest.TestCase):
    def test_label_tokenizer_contract(self):
        self.assertEqual(label_tokens(TokenizerFixture()), ([65, 66, 67], 1))

    @unittest.skipUnless(UPSTREAM.is_dir(), "Pinned upstream evaluator checkout required")
    def test_qa_metrics(self):
        partial = score("New York and Chicago", ["New York"], "nq", UPSTREAM)
        self.assertEqual(partial["exact_match"], 0)
        self.assertEqual(partial["accuracy"], 1)
        self.assertAlmostEqual(partial["f1"], 2 / 3)
        self.assertEqual(score("Yes indeed", ["yes"], "hotpotqa", UPSTREAM)["f1"], 0)
        self.assertEqual(score("a cat", ["dog", "cat"], "2wikimultihopqa", UPSTREAM)["exact_match"], 1)
        self.assertEqual(score(["Tokyo"], ["Tokyo"], "musique", UPSTREAM)["f1"], 1)
