import random
import unittest

from _fixtures import extension_imports  # noqa: F401
from adaptive_rag_extension.cost_router import ARMS, CostRouter, ZERO_ONE, calibrated


class CostRouterTests(unittest.TestCase):
    def test_zero_one_at_zero_lambda_is_argmax(self):
        rng = random.Random(19)
        values = [(0.5, 0.5, 0), (0, 0.5, 0.5), (0.25, 0.375, 0.37500000000000006)]
        for _ in range(500):
            row = [rng.random() for _ in ARMS]
            values.append(tuple(x / sum(row) for x in row))
        router = CostRouter(ZERO_ONE, (0, .2, 1), 0)
        for p in values:
            self.assertEqual(router.route(p).strategy, ARMS[max(range(3), key=p.__getitem__)])

    def test_strategy_rows_label_columns_and_trace(self):
        router = CostRouter(((.05, .2, .6), (.2, .3, .4), (.4, .2, .1)), (0, .2, 1), .3)
        decision = router.route(dict(A=.1, B=.2, C=.7))
        self.assertEqual(decision.strategy, "B")
        self.assertAlmostEqual(decision.expected_quality_loss, .36)
        self.assertAlmostEqual(decision.cost_penalty, .06)
        self.assertAlmostEqual(decision.total_risk, .42)
        self.assertAlmostEqual(decision.trace["A"]["total_risk"], .465)

    def test_bad_inputs_and_calibration(self):
        with self.assertRaises(ValueError):
            CostRouter(ZERO_ONE, (1, 2, 3), -1)
        router = CostRouter(ZERO_ONE, (0, .2, 1), .05)
        for p in [(0, .1, .1), (float("nan"), .5, .5), {"A": .5, "B": .5, "D": 0}, (-.1, .1, 1)]:
            with self.assertRaises(ValueError):
                router.route(p)
        self.assertEqual(calibrated((-1200, 0, 1200), 1), (0, 0, 1))
        self.assertAlmostEqual(sum(calibrated((-5, -4, -3), 1.023)), 1)
