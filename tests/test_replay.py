"""Unit tests use small synthetic fixtures only."""
import gzip
import hashlib
import io
import tarfile
import tempfile
import unittest
from pathlib import Path

from _fixtures import extension_imports  # noqa: F401
from adaptive_rag_extension.artifacts import safe_extract
from adaptive_rag_extension.baselines import adaptive_rows, aggregate, compare
from adaptive_rag_extension.io import index, read_json, read_lines, write_rows
from adaptive_rag_extension.metrics import official_prediction
from adaptive_rag_extension.replay import chain_steps, compare_ids, leak_counts, musique_aliases


def fixture_row(qid="q1", dataset="nq", strategy="A", **overrides):
    return {
        "llm": "flan_t5_xl", "dataset": dataset, "split": "test", "question_id": qid,
        "strategy": strategy, "status": "valid", "exact_match": 1, "f1": 1.0, "accuracy": 1,
        "retrieval_steps": 0, "metric_profile": "official_answer", **overrides,
    }


class ReplayTests(unittest.TestCase):
    def test_deterministic_compressed_jsonl(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "replay.jsonl.gz"
            expected = [{"text": "café", "latency": None}]
            write_rows(path, expected)
            original = hashlib.sha256(path.read_bytes()).digest()
            write_rows(path, expected)
            self.assertEqual(original, hashlib.sha256(path.read_bytes()).digest())
            self.assertEqual(expected, list(read_lines(path)))

    def test_duplicate_json_and_rows_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gateway.json"
            path.write_text('{"id": "x", "id": "y"}')
            with self.assertRaisesRegex(ValueError, "Duplicate JSON key"):
                read_json(path)
        with self.assertRaisesRegex(ValueError, "Duplicate record"):
            index([{"id": 1}, {"id": 1}], lambda row: row["id"])

    def test_id_alignment_tracks_both_missing_and_extra(self):
        self.assertEqual(compare_ids({"q1": 1}, {"q2": 2}), {"missing": ["q1"], "extra": ["q2"]})

    def test_steps_count_continuations_and_validate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chains.txt"
            path.write_text("\nfirst\nExit? No.\nExit? Yes.\n\nsecond\nExit? Yes.\n")
            self.assertEqual(chain_steps(path, {"first", "second"}), {"first": 2, "second": 1})
            with self.assertRaisesRegex(ValueError, "unknown or duplicate"):
                chain_steps(path, {"first"})

    def test_adaptive_uses_composite_identity(self):
        rows = [fixture_row(strategy="A"), fixture_row(strategy="C"), fixture_row(dataset="squad", strategy="C")]
        routes = [fixture_row(classifier_prediction="C")]
        self.assertEqual([row["classifier_prediction"] for row in adaptive_rows(rows, routes)], ["C"])
        with self.assertRaisesRegex(ValueError, "could not be joined"):
            adaptive_rows(rows, [fixture_row(qid="other", classifier_prediction="A")])
        with self.assertRaisesRegex(ValueError, "Invalid classifier strategy"):
            adaptive_rows(rows, [fixture_row(classifier_prediction=None)])

    def test_leakage_is_dataset_scoped(self):
        train = [fixture_row(), fixture_row(qid="q2")]
        test = [fixture_row(dataset="squad"), fixture_row(qid="q2")]
        self.assertEqual(leak_counts(train, test, lambda row: (row["dataset"], row["question_id"])), 1)

    def test_missing_metrics_maintain_explicit_denominators(self):
        rows = [fixture_row(), fixture_row(qid="q2", status="missing_prediction",
                    exact_match=None, f1=None, accuracy=None, retrieval_steps=None)]
        audit = {"runs": [], "coverage": [{"model": "flan_t5_xl", "dataset": "nq", "split": "test", "questions": 2}]}
        result = aggregate(rows, audit, "checkpoint")
        summary = next(iter(result.values()))
        self.assertEqual((summary["expected"], summary["f1_n"], summary["f1"]), (2, 1, 1.0))
        self.assertIsNone(summary["relative_time"])
        comparison = compare([("flan_t5_xl", "nq", "A", "f1", 100, "1")], result, "test")
        self.assertEqual(comparison[0]["explanation"], "Incomplete aligned denominator")
        macro = compare([("flan_t5_xl", "macro", "A", "f1", 100, "1")], result, "test")
        self.assertIsNone(macro[0]["reproduced_value"])

    def test_upstream_prediction_cleanup(self):
        self.assertEqual(official_prediction('"So the answer is: London."', "nq"), "London")
        self.assertEqual(official_prediction(["first", "second"], "hotpotqa"), "first second")
        self.assertEqual(official_prediction('["Pat", "Bob"]', "squad"), "Pat")

    def test_musique_gold_uses_final_subquestion_and_context(self):
        question = {"question_id": "2hop__17_22", "answers_objects": [{"spans": ["London"]}],
                    "contexts": [{"title": "London", "paragraph_text": "It is also called The Big Smoke."}]}
        self.assertEqual(musique_aliases(question, {"17": ["It"], "22": ["The Big Smoke", "New London"]}),
                         ["London", "The Big Smoke"])

    def test_archive_rejects_traversal_links_and_duplicates(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for member_names, is_link in [(["../escape"], False), (["link"], True), (["same", "same"], False)]:
                archive = root / "bad.tar.gz"
                with tarfile.open(archive, "w:gz") as bundle:
                    for name in member_names:
                        member = tarfile.TarInfo(name)
                        if is_link:
                            member.type = tarfile.SYMTYPE
                            member.linkname = "../escape"
                            bundle.addfile(member)
                        else:
                            member.size = 1
                            bundle.addfile(member, io.BytesIO(b"x"))
                with self.assertRaisesRegex(ValueError, "Unsafe archive entry"):
                    safe_extract(archive, root, 1)

    def test_missing_prediction_remains_json_null(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "scores.jsonl.gz"
            write_rows(path, [{"predicted_answer": None, "f1": None}])
            with gzip.open(path, "rt") as stream:
                self.assertIn('"predicted_answer": null', stream.read())


if __name__ == "__main__":
    unittest.main()
