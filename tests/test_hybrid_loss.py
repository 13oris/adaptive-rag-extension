import unittest

from _fixtures import extension_imports  # noqa: F401
from adaptive_rag_extension.cost_router import CostRouter, ZERO_ONE
from adaptive_rag_extension.hybrid_loss import hybrid_loss, normalize_empirical


class HybridLossTests(unittest.TestCase):
    def test_endpoints_and_routing(self):
        empirical = ((.18, .24, .21), (.12, .08, .14), (.2, .16, .04))
        normalized, scale = normalize_empirical(empirical)
        self.assertEqual(scale, .24)
        self.assertEqual(hybrid_loss(empirical, 0, scale), ZERO_ONE)
        self.assertEqual(hybrid_loss(empirical, 1, scale), normalized)
        for p in ((.2, .3, .5), (.4, .3, .3), (.01, .49, .50)):
            for alpha, expected in ((0, ZERO_ONE), (1, normalized)):
                self.assertEqual(CostRouter(hybrid_loss(empirical, alpha), (0, .2, 1), .05).route(p),
                                 CostRouter(expected, (0, .2, 1), .05).route(p))

    def test_single_scale_preserves_directional_loss_and_diagonal(self):
        empirical = ((.1, .2, .4), (.3, .2, .6), (.5, .7, 1))
        matrix = hybrid_loss(empirical, .25, 2)
        self.assertAlmostEqual(matrix[0][0], .0125)
        self.assertAlmostEqual(matrix[0][1], .775)
        self.assertAlmostEqual(matrix[1][0], .7875)

    def test_invalid_inputs_fail(self):
        matrix = ((.1, .2, .4), (.3, .2, .6), (.5, .7, 1))
        for alpha in (-1, 1.001, float("nan")):
            with self.assertRaises(ValueError):
                hybrid_loss(matrix, alpha)
        for scale in (0, -2, float("inf")):
            with self.assertRaises(ValueError):
                hybrid_loss(matrix, .5, scale)
