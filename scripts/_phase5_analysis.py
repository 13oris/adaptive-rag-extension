"""Development-only estimates and paired evaluation for cost-sensitive routing."""
from collections import defaultdict

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from adaptive_rag_extension.cost_router import ARMS, ZERO_ONE, CostRouter
from adaptive_rag_extension.metrics import SINGLE

SEED = 13370
LAMBDAS = (0, .001, .005, .01, .02, .05, .1, .2, .5, 1)
SHRINKAGE = (10, 30, 100)
BOOTSTRAPS = 2000
F1_MARGIN = .01
MIN_STEP_SAVING = .01
FIELDS = {"em": "exact_match", "f1": "f1", "accuracy": "accuracy", "steps": "retrieval_steps"}


class Data:
    def __init__(self, rows, live=False):
        self.datasets = np.array([r["dataset"] for r in rows])
        self.indices = {d: np.flatnonzero(self.datasets == d) for d in sorted(set(self.datasets))}
        self.raw = np.array([r["raw"] for r in rows])
        self.calibrated = np.array([r["calibrated"] for r in rows])
        self.argmax = self.raw.argmax(axis=1)
        fields = {"em": "em", "f1": "f1", "steps": "official_step", "retrievals": "retrieval_steps",
                  "generation_calls": "llm_calls", "strategy_latency_s": "strategy_end_to_end_s"} if live else FIELDS
        self.outcomes = {metric: np.array([[r["strategies"][a][field] for a in ARMS] for r in rows], dtype=float)
                         for metric, field in fields.items()}
        if live:
            self.outcomes["tokens"] = np.array([[r["strategies"][a]["input_tokens"] + r["strategies"][a]["output_tokens"]
                                                 for a in ARMS] for r in rows], dtype=float)
        if any(np.any(~np.isfinite(v)) or np.any(v < 0) for v in self.outcomes.values()):
            raise ValueError("A replay metric or cost is missing or invalid.")
        self.regret = self.outcomes["f1"].max(axis=1, keepdims=True) - self.outcomes["f1"]
        self.outcomes["regret"] = self.regret
        if not live:
            self.labels = np.array([ARMS.index(r["silver"]) for r in rows])

    def macro(self, values):
        return np.mean([values[ids].mean(axis=0) for ids in self.indices.values()], axis=0)


def average_cost(steps):
    means = steps.mean(axis=0)
    if means[2] <= 0:
        raise ValueError("Expected positive Multi-step cost.")
    return means / means[2]


def fit_loss(regret, labels, k):
    counts = np.bincount(labels, minlength=3)
    pool = regret.mean(axis=0)
    means = np.column_stack([regret[labels == y].mean(axis=0) if counts[y] else pool for y in range(3)])
    weight = np.divide(counts, counts + k, out=np.zeros(3), where=(counts + k) > 0)
    return means, means * weight + pool[:, None] * (1 - weight)


def matrix_report(data, k):
    empirical, shrinkage = fit_loss(data.regret, data.labels, k)
    rng = np.random.default_rng(SEED)
    classes = [np.flatnonzero(data.labels == y) for y in range(3)]
    boot = np.empty((BOOTSTRAPS, 2, 3, 3))
    for i in range(BOOTSTRAPS):
        selected = np.concatenate([rng.choice(ids, size=len(ids)) for ids in classes])
        boot[i] = fit_loss(data.regret[selected], data.labels[selected], k)
    lo, hi = np.quantile(boot, [.025, .975], axis=0)
    observed = [[float(v) if len(classes[j]) else None for j, v in enumerate(row)]
                for row in empirical]
    observed_ci = {name: [[float(v) if len(classes[j]) else None for j, v in enumerate(row)]
                          for row in limits[0]] for name, limits in (("lower95", lo), ("upper95", hi))}
    return {"order": list(ARMS), "rows": "strategy", "columns": "silver_label",
            "observed_empirical": {"matrix": observed, **observed_ci},
            "missing_label_columns": [a for a, ids in zip(ARMS, classes) if not len(ids)],
            "missing_label_routing_value": "pooled_development_regret_by_strategy",
            "label_count": {a: len(ids) for a, ids in zip(ARMS, classes)},
            "shrinkage_pseudo_count": k, "bootstrap_replicates": BOOTSTRAPS, "seed": SEED,
            "zero_one": {"matrix": ZERO_ONE},
            **{name: {"matrix": matrix.tolist(), "lower95": lo[i].tolist(), "upper95": hi[i].tolist(),
                      "max_absolute_asymmetry": float(np.abs(matrix - matrix.T).max())}
               for i, (name, matrix) in enumerate(zip(("empirical", "shrinkage"), [empirical, shrinkage]))}}


def route_many(p, matrix, cost, penalty):
    router = CostRouter(matrix, cost, penalty)
    return np.fromiter((ARMS.index(router.route(row).strategy) for row in p), dtype=int, count=len(p))


def probabilities_of_actions(actions):
    return np.eye(3)[actions] if actions.ndim == 1 else actions


def selected_values(values, actions):
    if actions.ndim == 1:
        return values[np.arange(len(actions)), actions]
    return (values * actions).sum(axis=1)


def measure(data, actions, ids=None, macro=False):
    values = {m: selected_values(v, actions) for m, v in data.outcomes.items()}
    chosen = probabilities_of_actions(actions)
    selected = ({name: data.macro(v) for name, v in values.items()} if macro else
                {name: v[ids].mean() for name, v in values.items()})
    rates = data.macro(chosen) if macro else chosen[ids].mean(axis=0)
    return {**{m: float(v) for m, v in selected.items()}, **{f"share_{a}": float(v) for a, v in zip(ARMS, rates)}}


def candidate_grid():
    for kind, strengths in (("zero_one", (0,)), ("empirical", (0,)), ("shrinkage", SHRINKAGE),
                            ("calibrated_empirical", (0,)), ("calibrated_shrinkage", SHRINKAGE)):
        for k in strengths:
            for penalty in LAMBDAS:
                yield kind, k, penalty


def cv(data, groups):
    rng = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    stratification = [f"{d}/{y}" for d, y in zip(data.datasets, data.labels)]
    n = len(groups)
    candidates = list(candidate_grid())
    predictions = {c: np.full(n, -1) for c in candidates}
    folds, fold_id = [], np.full(n, -1)
    for fold, (train, val) in enumerate(rng.split(np.zeros(n), stratification, groups)):
        if set(np.asarray(groups)[train]) & set(np.asarray(groups)[val]):
            raise ValueError("Duplicate question group crossed CV folds.")
        fold_id[val] = fold
        cost = average_cost(data.outcomes["steps"][train])
        one = data.argmax.copy()
        folds.append({"fold": fold, "kind": "raw_argmax", "shrinkage": 0, "lambda": 0, "n_fit": len(train),
                      "n_validation": len(val), **measure(data, one, val)})
        for kind, k, penalty in candidates:
            empirical, shrinkage = fit_loss(data.regret[train], data.labels[train], k)
            matrix = ZERO_ONE if kind == "zero_one" else shrinkage if "shrinkage" in kind else empirical
            p = data.calibrated if kind.startswith("calibrated") else data.raw
            actions = predictions[kind, k, penalty]
            actions[val] = route_many(p[val], matrix, cost, penalty)
            reportable = one.copy()
            reportable[val] = actions[val]
            folds.append({"fold": fold, "kind": kind, "shrinkage": k, "lambda": penalty, "n_fit": len(train),
                          "n_validation": len(val), **measure(data, reportable, val)})
    if np.any(fold_id < 0) or any(np.any(v < 0) for v in predictions.values()):
        raise ValueError("Incomplete out-of-fold predictions.")
    baseline = measure(data, data.argmax, macro=True)
    rows = [{"kind": "raw_argmax", "shrinkage": 0, "lambda": 0, "n": n, **baseline,
             "delta_f1": 0.0, "step_saving_rate": 0.0, "within_f1_margin": True, "meaningful_saving": False}]
    for (kind, k, penalty), actions in predictions.items():
        result = measure(data, actions, macro=True)
        delta = result["f1"] - baseline["f1"]
        saving = 1 - result["steps"] / baseline["steps"]
        rows.append({"kind": kind, "shrinkage": k, "lambda": penalty, "n": n, **result, "delta_f1": delta,
                     "step_saving_rate": saving, "within_f1_margin": delta >= -F1_MARGIN,
                     "meaningful_saving": saving >= MIN_STEP_SAVING})
    return rows, folds, predictions, fold_id


def choose(rows):
    candidates = [r for r in rows if r["kind"] in ("empirical", "shrinkage")]
    feasible = [r for r in candidates if r["within_f1_margin"] and r["meaningful_saving"]]
    quality_key = lambda r: (-r["f1"], r["steps"], r["lambda"], r["shrinkage"])
    efficiency_key = lambda r: (r["steps"], -r["f1"], r["lambda"], r["shrinkage"])
    return {"quality": min(candidates, key=quality_key),
            "balanced": min(feasible, key=efficiency_key) if feasible else rows[0],
            "efficiency": min(candidates, key=efficiency_key)}


def mixed_weights(cost, quality, target):
    """Maximize Development expected F1 at a fixed budget among static mixtures."""
    target = np.clip(target, min(cost), max(cost))
    candidates = [np.eye(3)[i] for i in range(3) if np.isclose(cost[i], target, atol=1e-12, rtol=0)]
    for lower in range(3):
        for upper in range(3):
            if cost[lower] < target < cost[upper]:
                high = (target - cost[lower]) / (cost[upper] - cost[lower])
                weights = np.zeros(3)
                weights[lower], weights[upper] = 1 - high, high
                candidates.append(weights)
    return max(candidates, key=lambda w: (float(w @ quality), *w)).tolist()


def diagnostics(data, frozen):
    n = len(data.raw)
    costs = frozen["cost"]
    k = frozen["ablation_shrinkage"]
    penalty = frozen["policies"]["balanced"]["lambda"]
    empirical = frozen["matrices"]["empirical"]
    shrinkage = frozen["matrices"]["shrinkage"]
    p = data.raw.copy()
    rng = np.random.default_rng(frozen["control_seed"])
    for ids in data.indices.values():
        p[ids] = p[rng.permutation(ids)]
    mixture = frozen["mixture"]
    fixed = np.broadcast_to(mixture, (n, 3))
    random = np.full(n, -1)
    for ids in data.indices.values():
        quotas = np.array(frozen["random_weights"]) * len(ids)
        counts = quotas.astype(int)
        counts[np.argsort(-(quotas - counts), kind="stable")[:len(ids) - counts.sum()]] += 1
        random[ids] = rng.permutation(np.repeat(np.arange(3), counts))
    chosen = frozen["policies"]["balanced"]
    shuffled_matrix = shrinkage[str(chosen["shrinkage"])] if chosen["kind"] == "shrinkage" else empirical
    shuffled = (p.argmax(axis=1) if chosen["kind"] == "raw_argmax"
                else route_many(p, shuffled_matrix, costs, penalty))
    result = {
        **{f"fixed_{a}": np.full(n, i) for i, a in enumerate(ARMS)},
        "raw_argmax": data.argmax,
        "zero_one_cost": route_many(data.raw, ZERO_ONE, costs, penalty),
        "empirical_lambda_zero": route_many(data.raw, empirical, costs, 0),
        "empirical_cost": route_many(data.raw, empirical, costs, penalty),
        "shrinkage_cost": route_many(data.raw, shrinkage[str(k)], costs, penalty),
        "calibrated_cost": route_many(data.calibrated, shrinkage[str(k)] if chosen["kind"] == "shrinkage" else empirical,
                                      costs, penalty),
        "budget_fixed_mixture": fixed, "budget_random": random,
        "uniform_random": rng.integers(0, 3, size=n),
        "probability_shuffled": shuffled,
        "oracle": data.outcomes["f1"].argmax(axis=1),
    }
    for name, spec in frozen["policies"].items():
        result[name] = (data.argmax if spec["kind"] == "raw_argmax" else
                        route_many(data.raw, frozen["matrices"][spec["kind"]] if spec["kind"] == "empirical" else
                                   shrinkage[str(spec["shrinkage"])], costs, spec["lambda"]))
    return result


def paired_bootstrap(data, decisions, reference="raw_argmax"):
    rng = np.random.default_rng(SEED)
    metrics = list(data.outcomes)
    names = list(decisions)
    ref = np.column_stack([selected_values(data.outcomes[m], decisions[reference]) for m in metrics])
    values = np.stack([np.column_stack([selected_values(data.outcomes[m], decisions[name]) for m in metrics])
                       for name in names], axis=1)
    deltas = values - ref[:, None, :]
    steps = metrics.index("steps")
    estimates = defaultdict(list)
    costs = defaultdict(list)
    for dataset, ids in data.indices.items():
        mass = np.zeros((BOOTSTRAPS, len(ids)), dtype=np.float64)
        for i in range(BOOTSTRAPS):
            mass[i] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids))) / len(ids)
        draws = (mass @ deltas[ids].reshape(len(ids), -1)).reshape(BOOTSTRAPS, len(names), -1)
        reference_cost = mass @ ref[ids, steps]
        for scope in (dataset, "macro", "single_hop" if dataset in SINGLE else "multi_hop"):
            estimates[scope].append(draws)
            costs[scope].append(reference_cost)

    rows = []
    for scope, matrices in estimates.items():
        draws = np.mean(matrices, axis=0)
        ref_step = np.mean(costs[scope], axis=0)
        saving = np.divide(-draws[:, :, steps], ref_step[:, None],
                           out=np.full_like(draws[:, :, steps], np.nan), where=ref_step[:, None] > 0)
        vectors = np.concatenate([draws, saving[:, :, None]], axis=2)
        lo, hi = np.nanquantile(vectors, [.025, .975], axis=0)
        for p, name in enumerate(names):
            for j, metric in enumerate([*metrics, "step_saving_rate"]):
                rows.append({"scope": scope, "policy": name, "reference": reference, "metric": metric,
                             "lower95": float(lo[p, j]), "upper95": float(hi[p, j]), "replicates": BOOTSTRAPS})
    return rows


def summarize(data, decisions):
    scopes = {**data.indices, "single_hop": np.flatnonzero(np.isin(data.datasets, list(SINGLE))),
              "multi_hop": np.flatnonzero(~np.isin(data.datasets, list(SINGLE)))}
    scopes = {"macro": None, "micro": np.arange(len(data.raw)), **{s: i for s, i in scopes.items() if len(i)}}
    results = []
    for scope, ids in scopes.items():
        reference = measure(data, decisions["raw_argmax"], ids, macro=scope == "macro")
        for name, actions in decisions.items():
            m = measure(data, actions, ids, macro=scope == "macro")
            results.append({"scope": scope, "policy": name, "n": len(data.raw) if ids is None else len(ids), **m,
                            "delta_em": m["em"] - reference["em"], "delta_f1": m["f1"] - reference["f1"],
                            "delta_steps": m["steps"] - reference["steps"],
                            "step_saving_rate": 1 - m["steps"] / reference["steps"] if reference["steps"] else None})
    return results
