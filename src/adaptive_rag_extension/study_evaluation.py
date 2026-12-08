"""Join frozen decisions to official cache outcomes and export the complete analysis."""
from collections import defaultdict
import json
import shutil
from pathlib import Path
from datetime import datetime, timezone

import numpy as np
import pyarrow.parquet as pq
from scipy.special import entr

from .io import digest, read_json, write_csv, write_json
from .study_data import ARMS, METRICS, arrays, key, load_outcomes
from .study_models import target_class
from .study_policy import macro_weights, oracle, realized
from .study_statistics import calibration, holm, paired_bootstrap


def examine(model, method, roster, em, steps, choice, cheapest, forecast, scope):
    mask = np.array([scope == "macro" or row["dataset"] == scope for row in roster])
    values = {
        "any_correct": em.any(axis=1),
        "all_correct": em.all(axis=1),
        "all_wrong": ~em.any(axis=1),
        "no_retrieval_sufficient": em[:, 0] == 1,
        "single_step_sufficient_when_a_wrong": (em[:, 0] == 0) & (em[:, 1] == 1),
        "multi_step_essential": (em[:, :2].sum(axis=1) == 0) & (em[:, 2] == 1),
        "a_to_b_rescue": em[:, 1] > em[:, 0], "a_to_b_harm": em[:, 1] < em[:, 0],
        "b_to_c_rescue": em[:, 2] > em[:, 1], "b_to_c_harm": em[:, 2] < em[:, 1],
        "c_no_em_improvement_over_b": em[:, 2] <= em[:, 1],
        "any_retrieval_harm_vs_a": (em[:, 1:] < em[:, :1]).any(axis=1),
        "selected_under_retrieval": (choice < cheapest) & (realized(choice, em) == 0) & em.any(axis=1),
        "selected_over_retrieval": (realized(choice, steps) > realized(cheapest, steps))
                                   & (realized(choice, em) <= realized(cheapest, em)),
        "avoidable_em_failure": em.max(axis=1) > realized(choice, em),
    }
    return [{"model": model, "policy": method, "scope": scope, "diagnostic": name,
             "count": int(flags[mask].sum()), "n": int(mask.sum()), "rate": float(flags[mask].mean())}
            for name, flags in values.items()]


def summary(model, split, budget, policy, values, arm, outcomes, roster, reference, predict_cost, budget_bound=None):
    weighting = {"macro": macro_weights(roster), "micro": np.full(len(roster), 1/len(roster))}
    datasets = np.array([r["dataset"] for r in roster])
    single = np.isin(datasets, ["squad", "nq", "trivia"])
    for label, mask in [("single_hop", single), ("multi_hop", ~single),
                        *[(d, datasets == d) for d in sorted(set(datasets))]]:
        weighting[label] = mask / mask.sum()
    indicators = np.eye(3)[arm] if arm.ndim == 1 else arm
    rows = []
    for scope, weight in weighting.items():
        actual_cost = float(weight @ values["retrieval_steps"])
        rows.append({"model": model, "split": split, "scope": scope, "policy": policy, "budget": budget,
                     "n": int(np.count_nonzero(weight)), "validation_em": reference.get("validation_em"),
                     "validation_steps": reference.get("validation_steps"), "coefficient": reference.get("coefficient"),
                     **{k: float(weight @ v) for k, v in values.items()},
                     "predicted_steps_common_head": float(weight @ predict_cost) if predict_cost is not None else None,
                     "em_regret": float(weight @ (outcomes["exact_match"].max(axis=1) - values["exact_match"])),
                     "f1_regret": float(weight @ (outcomes["f1"].max(axis=1) - values["f1"])),
                     "budget_em_regret": (float(budget_bound - weight @ values["exact_match"])
                                          if scope == "macro" and budget_bound is not None and actual_cost <= budget + 1e-12 else None),
                     "budget_violation": max(0.0, actual_cost - budget) if budget is not None and scope == "macro" else None,
                     "unused_budget": max(0.0, budget - actual_cost) if budget is not None and scope == "macro" else None,
                     **{f"rate_{a}": float(weight @ indicators[:, i]) for i, a in enumerate(ARMS)}})
    return rows


def comparisons(model, tracked, roster, config):
    primary = config["primary_budget"]
    references = [(name, primary) for name in (*config["primary_comparators"], "mba_reward", "hard_common")]
    references += [("always_b", None), ("clean_argmax", None)]
    target = tracked["proposed_bc", primary]
    columns, labels = [], []
    for ref in references:
        base = tracked[ref]
        admissible = (target["retrieval_steps"].mean() <= primary + 1e-12
                      and base["retrieval_steps"].mean() <= primary + 1e-12)
        for metric in ("exact_match", "f1", "retrieval_steps"):
            columns.append(target[metric] - base[metric])
            labels.append((ref[0], metric, admissible))
    values = np.column_stack(columns)
    boot = paired_bootstrap(values, roster, config["bootstrap_replicates"], config["seed"])
    estimates = macro_weights(roster) @ values
    cilo, cihi = np.quantile(boot, [0.025, 0.975], axis=0)
    rows = []
    main = []
    for i, (baseline, metric, feasible) in enumerate(labels):
        null = boot[:, i] - estimates[i]
        p = (1 + np.count_nonzero(np.abs(null) >= abs(estimates[i]) - 1e-12)) / (len(null) + 1)
        primary_test = (model == config["primary_model"] and baseline in config["primary_comparators"]
                        and metric == "exact_match")
        if primary_test:
            main.append(len(rows))
        rows.append({
            "model": model, "budget": primary, "comparison": "proposed_bc", "baseline": baseline,
            "metric": metric, "difference": float(estimates[i]), "ci95_low": float(cilo[i]),
            "ci95_high": float(cihi[i]), "paired_n": len(roster), "bootstrap_replicates": len(boot),
            "both_pass_cap": bool(feasible), "prespecified_primary_em": primary_test,
            "p_value": float(p) if feasible else None, "holm_p": None,
        })
    if main:
        corrected = holm([rows[i]["p_value"] if rows[i]["p_value"] is not None else 1.0 for i in main])
        for i, p in zip(main, corrected, strict=True):
            if rows[i]["both_pass_cap"]:
                rows[i]["holm_p"] = float(p)
    return rows


def failure_cases(roster, pool, em, steps, chosen, comparator, profile):
    conditions = {
        "all_correct": em.all(axis=1), "all_wrong": ~em.any(axis=1),
        "a_to_b_rescue": em[:, 1] > em[:, 0], "a_to_b_harm": em[:, 1] < em[:, 0],
        "b_to_c_rescue": em[:, 2] > em[:, 1], "b_to_c_harm": em[:, 2] < em[:, 1],
        "avoidable_failure": em.max(axis=1) > realized(chosen, em),
    }
    rng = np.random.default_rng(42)
    out, seen = [], set()
    for category, flags in conditions.items():
        eligible = [i for i in np.flatnonzero(flags) if i not in seen]
        for i in rng.permutation(eligible)[:6]:
            seen.add(i)
            item = roster[i]
            arms = [pool[key(item) + (a,)] for a in ARMS]
            out.append({"category": category, "dataset": item["dataset"], "question_id": item["question_id"],
                        "question": item["question"], "gold": json.dumps(arms[0]["ground_truth_answers"], ensure_ascii=False),
                        "chosen": ARMS[chosen[i]], "complexity_argmax": ARMS[comparator[i]],
                        "classification_entropy": float(entr(profile[i]).sum()),
                        **{f"answer_{a}": json.dumps(arms[j]["predicted_answer"], ensure_ascii=False) for j, a in enumerate(ARMS)},
                        **{f"em_{a}": int(em[i, j]) for j, a in enumerate(ARMS)},
                        "steps_C": int(steps[i, 2])})
    return out


def score(args, lock, roster):
    directory = args.output
    test_stamp = directory / "scored.json"
    if test_stamp.exists():
        raise ValueError("This frozen run already has a final test evaluation. Use the persisted outputs.")
    routing = read_json(directory / "routing.json")
    for field, relative in (("lock_sha256", "lock.json"), ("routes_sha256", "routes.parquet"),
                            ("predictions_sha256", "predictions.parquet")):
        if digest(directory / relative) != routing[field]:
            raise ValueError(f"Frozen {relative} changed after routing")
    accessed = datetime.now(timezone.utc).isoformat()
    config = lock["config"]
    test = [r for r in roster if r["assigned"] == "test"]
    ids = [key(r) for r in test]
    keys = set(ids)
    pools = load_outcomes(args.cache, test, lock["models"])
    routed = defaultdict(dict)
    for row in pq.read_table(directory / "routes.parquet").to_pylist():
        policy_key = row["model"], row["policy"], row["budget"]
        if key(row) in routed[policy_key]:
            raise ValueError(f"duplicate route {policy_key} {key(row)}")
        routed[policy_key][key(row)] = row["weights"] if row["arm"] is None else row["arm"]
    predicted = {(r["model"], *key(r)): r for r in pq.read_table(directory / "predictions.parquet").to_pylist()}
    output = defaultdict(list)
    primary = config["primary_budget"]
    for model, spec in lock["models"].items():
        y = arrays(pools[model], test)
        em, steps = y["exact_match"], y["retrieval_steps"]
        forecasts = [predicted[model, *k] for k in ids]
        posterior, raw, estimates, est_cost = [np.array([r[field] for r in forecasts]) for field in
                                               ("p_calibrated", "p_raw", "p_em", "predicted_costs")]
        labels = target_class(em, test, config)
        cheapest = oracle(em, steps)
        best_arms = np.where(em.any(axis=1), cheapest, 3)
        hard = raw.argmax(axis=1)
        cost_oracles = {cap: oracle(em, steps, cap) for cap in config["budgets"]}
        fractional = {cap: oracle(em, steps, cap, fractional=True) for cap in config["budgets"]}
        tracked, choices = {}, {}
        for choice in spec["policies"]:
            name, cap = choice["name"], choice["budget"]
            route_map = routed[model, name, cap]
            if route_map.keys() != keys:
                raise ValueError(f"Frozen routes disagree with test roster: {model}, {name}, {cap}")
            arm = np.array([route_map[k] for k in ids])
            values = {metric: realized(arm, matrix) for metric, matrix in y.items()}
            bound = None if cap is None else float(realized(
                fractional[cap] if arm.ndim == 2 else cost_oracles[cap], em).mean())
            output["metrics"].extend(summary(model, "test", cap, name, values, arm, y, test, choice,
                                             realized(arm, est_cost), bound))
            tracked[name, cap], choices[name, cap] = values, arm
        for label, cap, arm in (("unconstrained_oracle", None, cheapest),
                                *[("budget_oracle", b, a) for b, a in cost_oracles.items()],
                                *[("fractional_oracle", b, a) for b, a in fractional.items()]):
            values = {metric: realized(arm, matrix) for metric, matrix in y.items()}
            output["metrics"].extend(summary(model, "test", cap, label, values, arm, y, test, {}, None))
        output["bootstrap"].extend(comparisons(model, tracked, test, config))
        for task, p, gold in [("classifier_raw", raw, labels), ("classifier_calibrated", posterior, labels),
                              *[(f"em_{a}", estimates[:, i], em[:, i]) for i, a in enumerate(ARMS)]]:
            bins, scores = calibration(p, gold, task, model)
            output["reliability"].extend(bins)
            output["calibration"].append(scores)
        boundaries = np.linspace(0, np.log(3), 11)
        entropy = entr(posterior).sum(axis=1)
        ordered = np.sort(posterior, axis=1)
        margin = ordered[:, 2] - ordered[:, 1]
        for diagnostic, feature, edges in (("entropy", entropy, boundaries), ("margin", margin, np.linspace(0, 1, 11))):
            for i in range(10):
                selected = np.minimum(9, np.searchsorted(edges, feature, side="right") - 1) == i
                if selected.any():
                    output["uncertainty_regret"].append({
                        "model": model, "feature": diagnostic, "bin": i, "n": int(selected.sum()),
                        "mean_feature": float(feature[selected].mean()),
                        "regret": float((em.max(axis=1) - realized(hard, em))[selected].mean())})
        for threshold in np.linspace(0, 1, 21):
            covered = posterior.max(axis=1) >= threshold
            output["risk_coverage"].append({"model": model, "threshold": float(threshold), "n": int(covered.sum()),
                "coverage": float(covered.mean()), "em_regret": float((em.max(axis=1) - realized(hard, em))[covered].mean())
                if covered.any() else None})
        for source in range(3):
            for dest in range(4):
                output["confusion"].append({"model": model, "predicted_complexity": ARMS[source],
                    "optimal_em_arm": (ARMS + "∅")[dest], "n_optimal": int(((hard == source) & (best_arms == dest)).sum()),
                    "n_silver": int(((hard == source) & (labels == dest)).sum()) if dest < 3 else None})
            for a in range(3):
                output["loss_matrices"].append({"model": model, "train_complexity": ARMS[source], "arm": ARMS[a],
                    "loss": 1-spec["train_class_quality"][source][a], "expected_steps": spec["train_class_cost"][source][a]})
        proposed = choices["proposed_bc", primary]
        for a, left in enumerate(ARMS):
            for b, right in enumerate(ARMS):
                for name, target in (("proposed_bc", proposed), ("posterior_a", choices["posterior_a", primary])):
                    mask = (hard == a) & (target == b)
                    output["transitions"].append({"model": model, "policy": name, "from": left, "to": right,
                        "n": int(mask.sum()), "em_delta_sum": float((realized(target, em) - realized(hard, em))[mask].sum())})
        for name, choice in [("clean_argmax", hard), ("proposed_bc", proposed)]:
            for scope in ("macro", *config["datasets"]):
                output["failure_rates"].extend(examine(model, name, test, em, steps, choice, cheapest, posterior, scope))
        if model == config["primary_model"]:
            output["failure_cases"] = failure_cases(test, pools[model], em, steps, proposed, hard, posterior)
        print(f"{model}: scored {len(test)} fixed test questions, {len(spec['policies'])} policies", flush=True)
    macro = [r for r in output["metrics"] if r["scope"] == "macro"
             and r["policy"] not in ("unconstrained_oracle", "budget_oracle", "fractional_oracle")]
    output["frontier"] = [
        {**r, "metric": metric, "nondominated": not any(
            v["model"] == r["model"] and v["retrieval_steps"] <= r["retrieval_steps"] + 1e-12
            and v[metric] >= r[metric] - 1e-12
            and (v["retrieval_steps"] < r["retrieval_steps"] - 1e-12 or v[metric] > r[metric] + 1e-12)
            for v in macro)}
        for r in macro for metric in ("exact_match", "f1")
    ]
    historical = []
    with (Path(__file__).resolve().parents[2] / "results/tables/paper_comparison.csv").open() as stream:
        import csv
        for row in csv.DictReader(stream):
            if row["strategy"] == "adaptive":
                historical.append({k: row[k] for k in ("model", "dataset", "metric", "paper_table", "paper_value")})
    output["historical_adaptive"] = historical
    for name, rows in output.items():
        write_csv(args.tables / f"{name}.csv", rows)
    shutil.copyfile(directory / "selector_timing.csv", args.tables / "selector_timing.csv")
    shutil.copyfile(directory / "validation.csv", args.tables / "validation.csv")
    from .study_figures import plot
    plot(args.figures, output, config)
    provenance = {"test_outcome_access_utc": accessed, "test_evaluation_complete_utc": datetime.now(timezone.utc).isoformat(),
                  "lock_sha256": digest(directory / "lock.json"), **routing,
                  "test_n_per_model": len(test), "models": list(lock["models"]),
                  "output_sha256": {p.name: digest(p) for p in sorted(args.tables.glob("*.csv"))}}
    write_json(args.tables / "experiment_manifest.json", {**lock, "evaluation": provenance})
    write_json(test_stamp, provenance)
