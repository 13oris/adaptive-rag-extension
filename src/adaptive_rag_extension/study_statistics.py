"""Stratified group bootstrap and calibration diagnostics."""
from collections import defaultdict

import numpy as np


def paired_bootstrap(values, roster, n_replicates, seed):
    """Columns are per-question paired differences. Preserve group and dataset counts."""
    dataset_index, dataset_ids = np.unique([row["dataset"] for row in roster], return_inverse=True)
    totals = np.bincount(dataset_ids)
    groups = defaultdict(list)
    for i, row in enumerate(roster):
        groups[row["group"]].append(i)
    strata = defaultdict(list)
    for members in groups.values():
        signature = tuple(np.bincount(dataset_ids[members], minlength=len(dataset_index)))
        mass = (values[members] / totals[dataset_ids[members], None]).sum(axis=0) / len(dataset_index)
        strata[signature].append(mass)
    rng = np.random.default_rng(seed)
    out = np.zeros((n_replicates, values.shape[1]))
    for signature, masses in sorted(strata.items()):
        mass = np.array(masses)
        n_groups = len(mass)
        p = np.full(n_groups, 1 / n_groups)
        for i in range(0, n_replicates, 128):
            hi = min(i + 128, n_replicates)
            out[i:hi] += rng.multinomial(n_groups, p, size=hi-i) @ mass
    return out


def holm(values):
    adjusted = np.ones(len(values))
    running = 0.0
    for rank, i in enumerate(np.argsort(values)):
        running = min(1.0, max(running, (len(values) - rank) * values[i]))
        adjusted[i] = running
    return adjusted


def calibration(probability, target, task, model):
    if probability.ndim == 2:
        expected = probability.max(axis=1)
        observed = (probability.argmax(axis=1) == target).astype(float)
        one_hot = np.eye(probability.shape[1])[target]
        brier = np.square(probability - one_hot).sum(axis=1).mean()
        likelihood = probability[np.arange(len(target)), target]
    else:
        expected, observed = probability, target
        brier = np.square(probability - target).mean()
        likelihood = np.where(target == 1, probability, 1-probability)
    quantities = []
    bins = np.minimum(9, (expected * 10).astype(int))
    for b in range(10):
        mask = bins == b
        if mask.any():
            quantities.append({"model": model, "task": task, "bin": b, "n": int(mask.sum()),
                               "mean_probability": float(expected[mask].mean()),
                               "observed_rate": float(observed[mask].mean())})
    ece = sum(row["n"] * abs(row["mean_probability"] - row["observed_rate"]) for row in quantities) / len(target)
    return quantities, {"model": model, "task": task, "n": len(target), "ece": ece,
                        "brier": float(brier), "nll": float(-np.log(np.maximum(1e-15, likelihood)).mean())}
