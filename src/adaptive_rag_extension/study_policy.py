"""Frozen policy decisions. Realized cache outcomes enter validation and evaluator only."""
from dataclasses import dataclass

import numpy as np
from scipy.special import entr


FIXED_ARM = {"always_a": 0, "always_b": 1, "always_c": 2}
FAMILIES = ("proposed_bc", "posterior_a", "posterior_raw", "posterior_symmetric",
            "posterior_class_cost", "hard_common", "simple_cost", "constant_c",
            "f1_target", "mba_reward", "confidence_escalation")


def best_arm(utility, cost):
    tied = np.isclose(utility, utility.max(axis=1, keepdims=True), rtol=0, atol=1e-12)
    return np.argmin(np.where(tied, cost, np.inf), axis=1)


@dataclass(frozen=True)
class StrategySelector:
    name: str
    coefficient: float | None = None
    mixture: tuple | None = None

    def choose(self, heads, predicted):
        n = len(predicted["cost"])
        cost = predicted["cost"]
        name = self.name
        if name in FIXED_ARM:
            return np.full(n, FIXED_ARM[name])
        if name == "mixture":
            return np.broadcast_to(self.mixture, (n, 3))
        if self.coefficient is None and name in FAMILIES:
            return np.zeros(n, dtype=int)
        if name == "clean_argmax":
            return predicted["raw"].argmax(axis=1)
        if name == "confidence_escalation":
            arm = predicted["raw"].argmax(axis=1)
            uncertain = entr(predicted["posterior"]).sum(axis=1) > self.coefficient
            return np.minimum(2, arm + uncertain)
        if name == "mba_reward":
            values = heads.reward_heads[self.coefficient].predict(predicted["features"])
            return best_arm(values, cost)
        if name in ("posterior_a", "posterior_raw", "posterior_symmetric", "posterior_class_cost",
                    "hard_common", "simple_cost", "simple_fixed005"):
            probabilities = predicted["raw" if name == "posterior_raw"
                                      else "hard" if name in ("hard_common", "simple_cost", "simple_fixed005")
                                      else "posterior"]
            utility = probabilities if name == "posterior_symmetric" else probabilities @ heads.class_quality
            if name in ("posterior_class_cost", "simple_cost", "simple_fixed005"):
                cost = probabilities @ heads.class_cost
        else:
            utility = predicted["f1_quality" if name == "f1_target" else "direct"]
            if name == "constant_c":
                cost = np.broadcast_to(heads.cost_mean, cost.shape)
        return best_arm(utility - (self.coefficient or 0) * cost, cost)


def realized(arm, outcomes):
    if arm.ndim == 2:
        return (arm * outcomes).sum(axis=1)
    return outcomes[np.arange(len(arm)), arm]


def macro_weights(roster):
    datasets, mapping, counts = np.unique([row["dataset"] for row in roster], return_inverse=True, return_counts=True)
    return 1.0 / (len(datasets) * counts[mapping])


def choose_mixture(quality, costs, budget):
    candidates = [tuple(row) for row in np.eye(3)]
    for a in range(3):
        for b in range(a + 1, 3):
            if costs[a] == costs[b]:
                continue
            fraction = (budget - costs[b]) / (costs[a] - costs[b])
            if 0 <= fraction <= 1:
                row = [0.0, 0.0, 0.0]
                row[a], row[b] = float(fraction), float(1 - fraction)
                candidates.append(tuple(row))
    return min((row for row in candidates if costs @ row <= budget + 1e-12),
               key=lambda row: (-round(float(quality @ row), 12), float(costs @ row), tuple(-x for x in row)))


def freeze_policies(heads, validation, outcomes, config):
    predicted = heads.predict([row["question"] for row in validation])
    em, steps = (outcomes[k] for k in ("exact_match", "retrieval_steps"))
    macro = macro_weights(validation)
    base = [StrategySelector(name) for name in (*FIXED_ARM, "clean_argmax", "multilabel_argmax")]
    base.append(StrategySelector("simple_fixed005", 0.05))
    choices = []
    for name in FAMILIES:
        grid = list(heads.reward_heads) if name != "confidence_escalation" else np.linspace(0, np.log(3), 31)
        strategy = [StrategySelector(name, float(x)) for x in grid] + [StrategySelector(name)]
        candidate = [(policy, float(macro @ realized(arm, em)), float(realized(arm, steps).mean()), i)
                     for i, policy in enumerate(strategy)
                     for arm in [policy.choose(heads, predicted)]]
        for budget in config["budgets"]:
            policy, quality, cost, _ = min((c for c in candidate if c[2] <= budget + 1e-12),
                                          key=lambda c: (-round(c[1], 12), c[2], c[3]))
            choices.append((budget, policy, quality, cost))
    for budget in config["budgets"]:
        mixture = choose_mixture(macro @ em, steps.mean(axis=0), budget)
        choices.append((budget, StrategySelector("mixture", mixture=mixture),
                        float((macro @ em) @ mixture), float(steps.mean(axis=0) @ mixture)))
    for policy in base:
        arm = policy.choose(heads, predicted)
        choices.append((None, policy, float(macro @ realized(arm, em)), float(realized(arm, steps).mean())))
    return choices


def oracle(em, steps, budget=None, fractional=False):
    # EM is binary. The cheapest successful arm per question reduces this to a unit-value knapsack.
    available = em.any(axis=1)
    best = best_arm(em, steps)
    if budget is None:
        return best
    staged = np.flatnonzero(available)
    order = staged[np.argsort(steps[staged, best[staged]], kind="stable")]
    costs = steps[order, best[order]]
    limit = budget * len(em) if fractional else int(np.floor(budget * len(em) + 1e-12))
    accepted = int(np.sum(np.cumsum(costs) <= limit + 1e-12))
    arm = np.zeros(len(em), dtype=int)
    arm[order[:accepted]] = best[order[:accepted]]
    if not fractional:
        return arm
    weights = np.eye(3)[arm]
    if accepted < len(order):
        row = order[accepted]
        fraction = (limit - costs[:accepted].sum()) / costs[accepted]
        weights[row, 0] = 1 - fraction
        weights[row, best[row]] += fraction
    return weights
