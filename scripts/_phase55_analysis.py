"""Grouped Development selection and shared historical/live routing decisions."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from _phase5_analysis import (F1_MARGIN, LAMBDAS, MIN_STEP_SAVING, SEED, fit_loss, measure,
                              mixed_weights, route_many)
from adaptive_rag_extension.cost_router import ARMS, ZERO_ONE
from adaptive_rag_extension.hybrid_loss import hybrid_loss, normalize_empirical

ALPHAS = (0, .1, .25, .5, .75, .9, 1)
GRID = tuple((a, p) for a in ALPHAS for p in LAMBDAS)
NONTRIVIAL_SHARE = .01


def matrix_for(data, indices):
    if set(data.labels[indices]) != {0, 1, 2}:
        raise ValueError("A fitted revised matrix requires all three observed classes.")
    return fit_loss(data.regret[indices], data.labels[indices], 0)[0]


def make_folds(data, indices, groups, split_count, seed):
    # Merge only sparse dataset/class strata into their dataset before splitting.
    labels = np.array([f"{d}/{y}" for d, y in zip(data.datasets[indices], data.labels[indices])])
    group_subset = groups[indices]
    for dataset in sorted(set(data.datasets[indices])):
        member = data.datasets[indices] == dataset
        strata = {label: len(set(group_subset[labels == label])) for label in sorted(set(labels[member]))}
        anchor = max(strata, key=strata.__getitem__)
        for label, count in strata.items():
            if count < split_count:
                labels[labels == label] = anchor
    cv = StratifiedGroupKFold(split_count, shuffle=True, random_state=seed)
    for tr, va in cv.split(indices, labels, group_subset):
        train, validation = indices[tr], indices[va]
        if set(groups[train]) & set(groups[validation]):
            raise ValueError("Question group crosses the fold.")
        yield train, validation


def predict_grid(data, folds, cost):
    predicted = {c: np.full(len(data.raw), -1) for c in GRID}
    validation_ids = []
    for train, val in folds:
        matrix = matrix_for(data, train)
        _, scale = normalize_empirical(matrix)
        losses = {a: hybrid_loss(matrix, a, scale) for a in ALPHAS}
        validation_ids.extend(val)
        for a, penalty in GRID:
            predicted[a, penalty][val] = route_many(data.raw[val], losses[a], cost, penalty)
    if len(validation_ids) != len(set(validation_ids)) or any(
            np.any(actions[validation_ids] < 0) for actions in predicted.values()):
        raise ValueError("Invalid router out-of-fold coverage.")
    return predicted


def scoped_measure(data, actions, ids):
    keep = np.zeros(len(data.raw), dtype=bool)
    keep[ids] = True
    summaries = [measure(data, actions, sub[keep[sub]]) for sub in data.indices.values() if np.any(keep[sub])]
    return {k: float(np.mean([r[k] for r in summaries])) for k in summaries[0]}


def compare(data, actions, ids, baseline):
    m = scoped_measure(data, actions, ids)
    delta = m["f1"] - baseline["f1"]
    saving = 1 - m["steps"] / baseline["steps"]
    return {"n": len(ids), **m, "delta_f1": delta, "step_saving_rate": saving,
            "within_f1_margin": delta >= -F1_MARGIN, "step_saving_at_least_1pct": saving >= MIN_STEP_SAVING,
            "multiple_strategies": len(set(actions[ids])) >= 2,
            "nontrivial_strategy_share": max(m[f"share_{a}"] for a in ARMS) <= 1 - NONTRIVIAL_SHARE}


def select(rows, kind):
    eligible = [r for r in rows if (r["alpha"] == 1 if kind == "revised_empirical" else 0 < r["alpha"] < 1)]
    admissible = [r for r in eligible if r["within_f1_margin"] and r["step_saving_at_least_1pct"]]
    nondegenerate = [r for r in admissible if r["multiple_strategies"] and r["nontrivial_strategy_share"]]
    options = nondegenerate or admissible
    if options:
        winner = min(options, key=lambda r: (r["steps"], -r["f1"], r["alpha"], r["lambda"]))
    else:
        winner = min(eligible, key=lambda r: (-r["f1"], r["steps"], r["alpha"], r["lambda"]))
    return {**winner, "development_joint_target": bool(nondegenerate),
            "selection_status": "joint_target" if nondegenerate else "degenerate_tradeoff" if admissible else "quality_fallback"}


def nested_development(data, origins, groups, cost):
    indices = np.arange(len(data.raw))
    groups = np.asarray(groups)
    origins = np.asarray(origins)
    cohort_ids = {"all": indices, **{origin: np.flatnonzero(origins == origin) for origin in sorted(set(origins))}}
    kinds = ("revised_empirical", "hybrid")
    outer = list(make_folds(data, indices, groups, 5, SEED))
    prediction = predict_grid(data, outer, cost)
    sweep = []
    for scope, ids in cohort_ids.items():
        baseline = scoped_measure(data, data.argmax, ids)
        sweep.extend({"cohort": scope, "alpha": a, "lambda": penalty, **compare(data, action, ids, baseline)}
                     for (a, penalty), action in prediction.items())
    winning = {kind: select([r for r in sweep if r["cohort"] == "all"], kind) for kind in kinds}
    nested = {kind: np.full(len(data.raw), -1) for kind in kinds}
    per_fold = []
    for fold, (train, val) in enumerate(outer):
        inner = predict_grid(data, make_folds(data, train, groups, 4, SEED + fold + 1), cost)
        baseline = scoped_measure(data, data.argmax, train)
        inner_rows = [{"alpha": a, "lambda": penalty, **compare(data, action, train, baseline)}
                      for (a, penalty), action in inner.items()]
        for kind in kinds:
            choice = select(inner_rows, kind)
            nested[kind][val] = prediction[choice["alpha"], choice["lambda"]][val]
            per_fold.append({"outer_fold": fold, "kind": kind, "n_fit": len(train), "n_validation": len(val),
                             "selected": choice, "fit_label_n": np.bincount(data.labels[train], minlength=3).tolist()})
    for name, action in nested.items():
        if np.any(action < 0):
            raise ValueError(f"Incomplete nested predictions: {name}")
    summaries = {kind: {scope: compare(data, nested[kind], ids, scoped_measure(data, data.argmax, ids))
                        for scope, ids in cohort_ids.items()} for kind in kinds}
    return sweep, winning, prediction, outer, {"folds": per_fold, "held_out_router_performance": summaries}


def controls(data, actions, cost):
    vector = np.array(cost)
    target = float(np.clip(data.macro(vector[actions]), cost[0], cost[2]))
    fixed = mixed_weights(vector, data.macro(data.outcomes["f1"]), target)
    highest = (target - cost[0]) / (cost[2] - cost[0])
    return {"expected_normalized_cost": target, "fixed_weights": fixed, "random_weights": [1 - highest, 0.0, highest],
            "seed": SEED + 301}


def decisions(data, spec):
    n = len(data.raw)
    # Separate PRNG streams keep the shuffle stable across comparison additions.
    rng = np.random.default_rng(spec["controls"]["seed"])
    shuffled = data.raw.copy()
    lottery = np.zeros(n, dtype=int)
    for ids in data.indices.values():
        shuffled[ids] = shuffled[rng.permutation(ids)]
        weights = np.array(spec["controls"]["random_weights"])
        quotas = weights * len(ids)
        counts = quotas.astype(int)
        counts[np.argsort(-(quotas-counts), kind="stable")[:len(ids)-counts.sum()]] += 1
        lottery[ids] = rng.permutation(np.repeat(np.arange(3), counts))
    output = {"raw_argmax": data.argmax}
    for name, setting in spec["routes"].items():
        output[name] = route_many(data.raw, setting["loss"], spec["cost"], setting["lambda"])
    h = spec["routes"]["hybrid"]
    return {**output, **{f"fixed_{a}": np.full(n, i) for i, a in enumerate(ARMS)},
            "budget_fixed_mixture": np.broadcast_to(spec["controls"]["fixed_weights"], (n, 3)),
            "budget_random": lottery,
            "probability_shuffled": route_many(shuffled, h["loss"], spec["cost"], h["lambda"]),
            "oracle": data.outcomes["f1"].argmax(axis=1)}


def finalize_routes(chosen, empirical, old):
    balanced = old["policies"]["balanced"]
    family = old["matrices"].get(balanced["kind"])
    if balanced["kind"] == "shrinkage":
        family = family[str(balanced["shrinkage"])]
    routes = {"frozen_zero_one_cost": {"alpha": 0, "lambda": balanced["lambda"], "loss": ZERO_ONE},
              "frozen_empirical_balanced": {"alpha": None, "lambda": balanced["lambda"],
                                            "loss": ZERO_ONE if family is None else family}}
    _, scale = normalize_empirical(empirical)
    for name, row in chosen.items():
        routes[name] = {"alpha": row["alpha"], "lambda": row["lambda"],
                        "loss": hybrid_loss(empirical, row["alpha"], scale)}
    return routes, scale
