"""Synthetic policy, grouping and paired-bootstrap acceptance checks."""
import itertools
import tempfile
import unittest
from pathlib import Path

from _fixtures import extension_imports  # noqa: F401

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.linear_model import Ridge

from adaptive_rag_extension.io import write_rows
from adaptive_rag_extension.study_data import load_outcomes, locked_split
from adaptive_rag_extension.study_models import fit_reward_grid
from adaptive_rag_extension.study_policy import best_arm, choose_mixture, oracle, realized
from adaptive_rag_extension.study_statistics import holm, paired_bootstrap


class StudyTests(unittest.TestCase):
    def test_cost_ties_use_low_cost_then_fixed_arm(self):
        self.assertEqual(best_arm(np.ones((2, 3)), np.array([[5, 0, 0], [0, 0, 1]])).tolist(), [1, 0])

    def test_budget_mix_and_fractional_oracle(self):
        mix = choose_mixture(np.array([.1, .4, .9]), np.array([0., 1., 2.]), 1.)
        self.assertAlmostEqual(np.dot(mix, [0, 1, 2]), 1.)
        self.assertAlmostEqual(np.dot(mix, [.1, .4, .9]), .5)
        em = np.array([[1, 0, 1], [0, 1, 1], [0, 0, 1], [0, 0, 0]])
        steps = np.array([[0, 1, 3], [0, 1, 3], [0, 1, 2], [0, 1, 5]])
        last = -1
        for limit in range(6):
            b = limit / len(em)
            result = oracle(em, steps, b)
            truth = max(realized(np.array(arms), em).sum() for arms in itertools.product(range(3), repeat=len(em))
                        if realized(np.array(arms), steps).sum() <= limit)
            em_count = realized(result, em).sum()
            self.assertEqual(em_count, truth)
            self.assertGreaterEqual(em_count, last)
            last = em_count
        weights = oracle(em, steps, .5, fractional=True)
        np.testing.assert_allclose(weights.sum(axis=1), 1)
        self.assertAlmostEqual(realized(weights, em).sum(), 2.5)

    def test_reward_grid_is_direct_ridge_regression(self):
        rng = np.random.default_rng(2)
        x = csr_matrix(rng.normal(size=(12, 19)))
        test = csr_matrix(rng.normal(size=(7, 19)))
        em, steps = rng.normal(size=(2, 12, 3))
        weights = [0.0, .22, 10.]
        grid = fit_reward_grid(x, em, steps, weights)
        for weight in weights:
            direct = Ridge(alpha=1.0, tol=1e-12, solver="lsqr").fit(x, em - weight * steps).predict(test)
            np.testing.assert_allclose(grid[weight].predict(test), direct, atol=1e-9)

    def test_cross_dataset_alias_and_raw_id_overlap(self):
        source = [{"dataset": "a", "question_id": f"x{i}", "question": f"Unique dev text {i}", "split": "dev_500"}
                  for i in range(20)]
        source += [{"dataset": "b", "question_id": f"y{i}", "question": f"Different dev text {i}", "split": "dev_500"}
                   for i in range(20)]
        source += [{"dataset": "b", "question_id": "test", "question": "UNIQUE dev text 0!", "split": "test"},
                   {"dataset": "a", "question_id": "y0", "question": "Different wording", "split": "test"}]
        rows = locked_split(source, [], {"seed": 42}, "full")
        excluded = {(r["dataset"], r["question_id"]) for r in rows if r["assigned"] == "excluded_dev_overlap"}
        self.assertEqual(excluded, {("a", "x0"), ("b", "y0")})
        train = {r["group"] for r in rows if r["assigned"] == "train"}
        validation = {r["group"] for r in rows if r["assigned"] == "validation"}
        self.assertFalse(train & validation)

    def test_test_outcome_mutation_does_not_reach_fit_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cache.jsonl.gz"
            dev = {"dataset": "a", "question_id": "x", "llm": "m", "strategy": "A",
                   "split": "dev_500", "status": "valid", "exact_match": 1, "f1": 1, "accuracy": 1, "retrieval_steps": 0}
            test = {**dev, "split": "test", "question_id": "test"}
            write_rows(path, [test, dev])
            first = load_outcomes(path, [dev], ["m"])
            write_rows(path, [dev, {**test, "exact_match": "sentinel", "status": "poisoned"}])
            self.assertEqual(first, load_outcomes(path, [dev], ["m"]))

    def test_group_bootstrap_preserves_cross_dataset_pairing(self):
        roster = [{"dataset": d, "group": g} for d in "ab" for g in "xy"]
        values = np.array([[1], [-1], [-1], [1]])
        out = paired_bootstrap(values, roster, 50, 42)
        np.testing.assert_allclose(out, 0)
        np.testing.assert_allclose(holm([.04, .01]), [.04, .02])
