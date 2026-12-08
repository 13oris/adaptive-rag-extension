"""Describe interpolation between frozen test points. Never select a test policy."""
import argparse
import csv
from pathlib import Path
from collections import defaultdict

from _common import ROOT
from adaptive_rag_extension.io import write_csv


def interpolate(points, target):
    candidates = {}
    for x, y in points:
        candidates[x] = max(y, candidates.get(x, y))
    ordered = sorted(candidates.items())
    for x, y in ordered:
        if abs(x - target) <= 1e-12:
            return y, x, x
    for (left, a), (right, b) in zip(ordered, ordered[1:]):
        if left < target < right:
            return a + (b - a) * (target - left) / (right - left), left, right
    return None, None, None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables/strategy_study")
    args = parser.parse_args()
    with (args.tables / "metrics.csv").open() as stream:
        rows = [r for r in csv.DictReader(stream) if r["scope"] == "macro"]
    baselines = {r["model"]: r for r in rows if r["policy"] == "always_b"}
    groups = defaultdict(list)
    for row in rows:
        if row["budget"]:
            groups[row["model"], row["policy"]].append(row)
    results = []
    for (model, policy), group in groups.items():
        for metric in ("exact_match", "f1"):
            points = [(float(r["retrieval_steps"]), float(r[metric])) for r in group]
            quality, low, high = interpolate(points, 1.0)
            target = float(baselines[model][metric])
            # Minimum realized cost over the segments of the budget-ordered frozen curve.
            ordered = [(float(r["retrieval_steps"]), float(r[metric])) for r in sorted(group, key=lambda r: float(r["budget"]))]
            eligible = [cost for cost, value in ordered if abs(value-target) < 1e-12]
            for (c1, q1), (c2, q2) in zip(ordered, ordered[1:]):
                if min(q1, q2) < target < max(q1, q2):
                    eligible.append(c1 + (c2-c1) * (target-q1) / (q2-q1))
            results.append({"model": model, "policy": policy, "metric": metric,
                            "matched_realized_steps": 1.0, "interpolated_quality": quality,
                            "cost_interpolation_low": low, "cost_interpolation_high": high,
                            "matched_quality_always_b": target,
                            "interpolated_cost_at_always_b_quality": min(eligible, default=None),
                            "interpretation": "descriptive interpolation; no test policy selection"})
    write_csv(args.tables / "matched_cost_descriptive.csv", results)


if __name__ == "__main__":
    main()
