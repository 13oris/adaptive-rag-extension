"""Measure error structure and predictive signal without changing frozen routes."""
import argparse
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import joblib
import numpy as np
import pyarrow.parquet as pq
from scipy.special import entr
from sklearn.metrics import average_precision_score, roc_auc_score
from threadpoolctl import threadpool_limits

from run_strategy_study import load_lock
from _common import ROOT
from adaptive_rag_extension.io import digest, read_json, write_csv, write_json
from adaptive_rag_extension.study_data import ARMS, arrays, key, load_outcomes
from adaptive_rag_extension.study_models import target_class
from adaptive_rag_extension.study_policy import oracle, realized
from adaptive_rag_extension.study_statistics import paired_bootstrap


def complexity_patterns(model, test, y, hard, config):
    em, steps = y["exact_match"], y["retrieval_steps"]
    optimal = np.where(em.any(axis=1), oracle(em, steps), 3)
    silver = target_class(em, test, config)
    hop = ["single" if row["dataset"] in config["single_hop"] else "multi" for row in test]
    groups = defaultdict(list)
    for i, row in enumerate(test):
        pattern = "".join(str(int(bit)) for bit in em[i])
        for label, value in (("dataset_hop", hop[i]), ("outcome_priority", ARMS[silver[i]]),
                             ("clean_prediction", ARMS[hard[i]])):
            for scope in ("macro", row["dataset"]):
                groups[scope, label, value, pattern, (ARMS + "∅")[optimal[i]]].append(i)
    for (scope, label, value, pattern, best), indices in sorted(groups.items()):
        yield {"model": model, "scope": scope, "label_source": label, "label": value,
               "em_pattern_ABC": pattern, "cheapest_correct_arm": best, "n": len(indices),
               "c_steps_mean": float(steps[indices, 2].mean()),
               "c_steps_variance": float(steps[indices, 2].var())}


def arm_transitions(model, test, y, config):
    pairs = list(combinations(range(len(ARMS)), 2))
    em, steps = y["exact_match"], y["retrieval_steps"]
    delta = np.column_stack([em[:, hi] - em[:, lo] for lo, hi in pairs])
    draws = paired_bootstrap(delta, test, config["bootstrap_replicates"], config["seed"])
    intervals = np.quantile(draws, [0.025, 0.975], axis=0)
    for scope in ("macro", *config["datasets"]):
        mask = np.array([scope == "macro" or row["dataset"] == scope for row in test])
        for j, (lo, hi) in enumerate(pairs):
            gains = delta[mask, j]
            rescue = int((gains == 1).sum())
            harm = int((gains == -1).sum())
            wrong = int((em[mask, lo] == 0).sum())
            correct = int(mask.sum()) - wrong
            yield {"model": model, "scope": scope, "from": ARMS[lo], "to": ARMS[hi],
                   "n": int(mask.sum()), "rescue": rescue, "harm": harm,
                   "rescue_given_wrong": rescue / wrong if wrong else None,
                   "harm_given_correct": harm / correct if correct else None,
                   "delta_em": float(gains.mean()),
                   "delta_em_ci95_low": float(intervals[0, j]) if scope == "macro" else None,
                   "delta_em_ci95_high": float(intervals[1, j]) if scope == "macro" else None,
                   "additional_steps": float((steps[mask, hi] - steps[mask, lo]).mean())}


def confidence_diagnostics(model, posterior, em, hard):
    ordered = np.sort(posterior, axis=1)
    chosen_em = realized(hard, em)
    targets = {"chosen_wrong": chosen_em == 0, "avoidable_error": em.max(axis=1) > chosen_em}
    scores = {"entropy": entr(posterior).sum(axis=1), "one_minus_max": 1 - ordered[:, -1],
              "negative_margin": ordered[:, -2] - ordered[:, -1]}
    for target, outcome in targets.items():
        defined = np.unique(outcome).size > 1
        for metric, confidence in scores.items():
            yield {"model": model, "outcome": target, "score": metric, "n": len(outcome),
                   "positive_rate": float(outcome.mean()),
                   "auroc": float(roc_auc_score(outcome, confidence)) if defined else None,
                   "auprc": float(average_precision_score(outcome, confidence)) if defined else None}


def gain_bins(model, validation_em, test_em, observed_em):
    for lo, hi in combinations(range(len(ARMS)), 2):
        validation_gain = validation_em[:, hi] - validation_em[:, lo]
        test_gain = test_em[:, hi] - test_em[:, lo]
        actual_gain = observed_em[:, hi] - observed_em[:, lo]
        edges = np.unique(np.quantile(validation_gain, np.linspace(0.2, 0.8, 4)))
        bins = np.searchsorted(edges, test_gain, side="right")
        for i in range(len(edges) + 1):
            mask = bins == i
            yield {"model": model, "from": ARMS[lo], "to": ARMS[hi], "bin": i,
                   "validation_lower": float(edges[i - 1]) if i > 0 else None,
                   "validation_upper": float(edges[i]) if i < len(edges) else None,
                   "test_n": int(mask.sum()),
                   "mean_predicted_gain": float(test_gain[mask].mean()) if mask.any() else None,
                   "mean_observed_gain": float(actual_gain[mask].mean()) if mask.any() else None}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/replay.jsonl.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "results/raw/strategy_study/full")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables/strategy_study")
    args = parser.parse_args()
    lock, roster = load_lock(args)
    validation = [row for row in roster if row["assigned"] == "validation"]
    test = [row for row in roster if row["assigned"] == "test"]
    predictions_path = args.output / "predictions.parquet"
    scored = read_json(args.output / "scored.json")
    if (digest(args.output / "lock.json") != scored["lock_sha256"] or
            digest(predictions_path) != scored["predictions_sha256"]):
        raise ValueError("Frozen forecasts differ from completed evaluation")
    forecasts = {(row["model"], *key(row)): row for row in pq.read_table(predictions_path).to_pylist()}
    output = defaultdict(list)

    # Fix gain bin edges from validation features before reading test outcomes.
    validation_forecasts, train_mean_costs = {}, {}

    with threadpool_limits(limits=1):
        for model, spec in lock["models"].items():
            path = args.output / spec["estimator_file"]
            if digest(path) != spec["estimator_sha256"]:
                raise ValueError("Frozen estimator hash mismatch")
            heads = joblib.load(path)
            train_mean_costs[model] = heads.cost_mean[2]
            validation_forecasts[model] = heads.predict([row["question"] for row in validation])["direct"]
        outcomes = load_outcomes(args.cache, test, lock["models"])
        for model in lock["models"]:
            y = arrays(outcomes[model], test)
            rows = [forecasts[model, *key(row)] for row in test]
            posterior, test_em, cost = [np.array([row[field] for row in rows]) for field in
                                        ("p_calibrated", "p_em", "predicted_costs")]
            hard = posterior.argmax(axis=1)
            output["complexity_patterns"].extend(complexity_patterns(model, test, y, hard, lock["config"]))
            output["arm_rescue_harm"].extend(arm_transitions(model, test, y, lock["config"]))
            output["confidence_discrimination"].extend(confidence_diagnostics(model, posterior, y["exact_match"], hard))
            output["pairwise_gain_reliability"].extend(gain_bins(
                model, validation_forecasts[model], test_em, y["exact_match"]))
            actual = y["retrieval_steps"][:, 2]
            output["c_step_error"].append({"model": model, "test_n": len(test),
                "predicted_cost_mae": float(np.abs(cost[:, 2] - actual).mean()),
                "train_mean_cost_mae": float(np.abs(train_mean_costs[model] - actual).mean())})
            print(f"{model}: completed diagnostic analysis of {len(test)} frozen questions", flush=True)
    paths = []
    for name, rows in output.items():
        path = args.tables / f"{name}.csv"
        write_csv(path, rows)
        paths.append(path)
    write_json(args.tables / "diagnostics_manifest.json", {
        "source_lock_sha256": scored["lock_sha256"], "source_forecasts_sha256": scored["predictions_sha256"],
        "diagnostic_code_sha256": digest(Path(__file__)), "bootstrap_replicates": lock["config"]["bootstrap_replicates"],
        "output_sha256": {path.name: digest(path) for path in paths},
    })


if __name__ == "__main__":
    main()
