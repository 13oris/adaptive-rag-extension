"""Cost-sensitive A/B/C routing without model or array-library dependencies."""
from dataclasses import dataclass
from math import exp, isclose, isfinite

ARMS = "ABC"
ZERO_ONE = tuple(tuple(float(s != y) for y in ARMS) for s in ARMS)


def probabilities(values):
    if isinstance(values, dict):
        if set(values) != set(ARMS):
            raise ValueError("Expected exactly the A/B/C probability keys.")
        values = tuple(values[a] for a in ARMS)
    else:
        values = tuple(values)
    if (len(values) != 3 or any(not isfinite(p) or p < 0 or p > 1 for p in values)
            or not isclose(sum(values), 1, abs_tol=1e-6)):
        raise ValueError("Expected three finite nonnegative probabilities summing to one.")
    total = sum(values)
    return tuple(p / total for p in values)


def calibrated(logits, temperature):
    logits = tuple(logits)
    if (len(logits) != 3 or any(not isfinite(v) for v in logits)
            or not isfinite(temperature) or temperature <= 0):
        raise ValueError("Expected three finite logits and positive temperature.")
    highest = max(logits)
    masses = tuple(exp((v - highest) / temperature) for v in logits)
    return tuple(v / sum(masses) for v in masses)


@dataclass(frozen=True)
class Decision:
    strategy: str
    expected_quality_loss: float
    cost_penalty: float
    total_risk: float
    trace: dict


class CostRouter:
    def __init__(self, loss, cost, penalty):
        self.loss = tuple(tuple(row) for row in loss)
        self.cost = tuple(cost)
        self.penalty = penalty
        if (len(self.loss) != 3 or any(len(row) != 3 for row in self.loss)
                or len(self.cost) != 3 or any(not isfinite(x) or x < 0
                for x in (*self.cost, penalty, *(x for row in self.loss for x in row)))):
            raise ValueError("Expected nonnegative finite 3×3 loss, length-3 cost and lambda.")

    def route(self, values):
        p = probabilities(values)
        quality = tuple(sum(x * y for x, y in zip(row, p)) for row in self.loss)
        penalty = tuple(self.penalty * c for c in self.cost)
        risk = tuple(q + c for q, c in zip(quality, penalty))
        if not all(isfinite(r) for r in risk):
            raise ValueError("Nonfinite routing risk.")
        # Algebraically equivalent and preserves even near-tied Argmax when 1-p rounds.
        criterion = tuple(-v for v in p) if self.loss == ZERO_ONE and self.penalty == 0 else risk
        winner = min(range(3), key=criterion.__getitem__)
        trace = {a: {"expected_quality_loss": quality[i], "cost_penalty": penalty[i], "total_risk": risk[i]}
                 for i, a in enumerate(ARMS)}
        return Decision(ARMS[winner], quality[winner], penalty[winner], risk[winner], trace)
