import argparse
from dataclasses import asdict
from datetime import datetime, timezone
import importlib.metadata
import platform
from pathlib import Path
import subprocess
from time import perf_counter

import joblib
import numpy as np
from threadpoolctl import threadpool_limits
import pyarrow as pa
import pyarrow.parquet as pq

from _common import ROOT
from adaptive_rag_extension.io import digest, read_json, write_json, write_csv
from adaptive_rag_extension.study_data import metadata, candidate_pairs, locked_split, load_outcomes, arrays, audit_counts
from adaptive_rag_extension.study_models import fit_heads
from adaptive_rag_extension.study_policy import freeze_policies, StrategySelector, best_arm


def now():
    return datetime.now(timezone.utc).isoformat()


def fit(args):
    directory = args.output
    if (directory / "lock.json").exists():
        raise ValueError("Choose a new output directory. The existing run is frozen.")
    config_path = ROOT / "configs/strategy_study.json"
    review_path = ROOT / "configs/near_duplicate_review.json"
    config = read_json(config_path)
    models = config["models"] if args.stage == "full" else [config["primary_model"]]
    reviewed = read_json(review_path)
    items = metadata(args.cache)
    candidates = candidate_pairs(items, config["near_duplicate_cosine"])
    if [(r["a"], r["b"], r["cosine"]) for r in candidates] != [
        (r["a"], r["b"], r["cosine"]) for r in reviewed
    ]:
        raise ValueError("Candidate list changed. Review new text pairs before fitting.")
    roster = locked_split(items, reviewed, config, args.stage)
    split_file = directory / "split.json"
    write_json(split_file, roster)
    train = [r for r in roster if r["assigned"] == "train"]
    validation = [r for r in roster if r["assigned"] == "validation"]
    for a in (train, validation):
        assert all(r["split"] == "dev_500" for r in a)
    print("Split:", audit_counts(roster), flush=True)
    pools = load_outcomes(args.cache, train + validation, models)
    model_records = {}
    dev_rows = []
    for model in models:
        start = perf_counter()
        yt, yv = (arrays(pools[model], rows) for rows in (train, validation))
        heads, model_meta = fit_heads(train, validation, yt, yv, config)
        policies = freeze_policies(heads, validation, yv, config)
        model_file = directory / f"{model}.joblib"
        joblib.dump(heads, model_file, compress=3)
        model_records[model] = {
            "estimator_file": model_file.name, "estimator_sha256": digest(model_file),
            "fit_and_policy_seconds": perf_counter() - start, **model_meta,
            "policies": [{"budget": b, **asdict(p), "validation_em": q, "validation_steps": c}
                         for b, p, q, c in policies],
        }
        for b, p, q, c in policies:
            dev_rows.append({"model": model, "policy": p.name, "budget": b,
                             "validation_em": q, "validation_steps": c})
        main = [row for row in dev_rows if row["model"] == model and row["budget"] == 1 and
                row["policy"] in {"proposed_bc", "posterior_a", "mixture", "mba_reward"}]
        print(f"{model} frozen validation settings: {main}", flush=True)
    code_files = [*sorted((ROOT / "src/adaptive_rag_extension").glob("study_*.py")), Path(__file__).resolve()]
    lock = {
        "stage": args.stage, "frozen_at_utc": now(), "test_outcomes_used": False,
        "code_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "code_sha256": {str(p.relative_to(ROOT)): digest(p) for p in code_files},
        "cache_sha256": digest(args.cache), "split_sha256": digest(split_file),
        "config_sha256": digest(config_path), "near_duplicate_review_sha256": digest(review_path),
        "upstream_commit": read_json(ROOT / "data/manifests/sources.json")["commit"],
        "protocol_sha256": {p.name: digest(p) for p in sorted((ROOT / "research/work").glob("*.md"))},
        "dataset_counts": audit_counts(roster), "config": config, "models": model_records,
        "features": ["question text: word TF-IDF 1–2", "question text: char TF-IDF 3–5",
                     "question text: scaled length, interrogatives, conjunctions"],
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {n: importlib.metadata.version(n) for n in (
            "numpy", "scipy", "scikit-learn", "joblib", "threadpoolctl", "pyarrow", "matplotlib")},
        "outputs": {"decisions": "routes.parquet", "predictions": "predictions.parquet",
                    "tables": "results/tables/strategy_study", "figures": "results/figures/strategy_study"},
    }
    write_csv(directory / "validation.csv", dev_rows)
    write_json(directory / "lock.json", lock)
    print(f"Frozen lock {digest(directory / 'lock.json')}", flush=True)


def load_lock(args):
    directory = args.output
    lock = read_json(directory / "lock.json")
    for name, sha in lock["code_sha256"].items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Frozen study code changed: {name}")
    if digest(directory / "split.json") != lock["split_sha256"] or digest(args.cache) != lock["cache_sha256"]:
        raise ValueError("Split or cache differs from the frozen lock")
    return lock, read_json(directory / "split.json")


def selector(spec):
    return StrategySelector(spec["name"], spec["coefficient"], spec["mixture"])


def timed_route(heads, policy, text):
    from scipy.special import softmax
    from adaptive_rag_extension.study_models import binary_prob

    x = heads.features.transform([text])
    if policy.name == "clean_argmax":
        return heads.complexity.predict(x)
    cost = np.column_stack((np.zeros(1), np.ones(1), np.clip(heads.c_head.predict(x), *heads.c_range)))
    weight = policy.coefficient
    if weight is None:
        return np.zeros(1, dtype=int)
    if policy.name == "mba_reward":
        return best_arm(heads.reward_heads[weight].predict(x), cost)
    if policy.name == "posterior_a":
        probability = softmax(heads.complexity.decision_function(x) / heads.temperature, axis=1)
        quality = probability @ heads.class_quality
    else:
        quality = np.column_stack([binary_prob(head, x) for head in heads.em_heads])
    return best_arm(quality - weight * cost, cost)


def route(args):
    directory = args.output
    lock, roster = load_lock(args)
    test = [r for r in roster if r["assigned"] == "test"]
    if not test:
        raise ValueError("Test routing requires a full stage lock")
    question_texts = [row["question"] for row in test]
    decisions, forecasts, timings = [], [], []
    timing_sample = np.random.default_rng(lock["config"]["seed"]).choice(len(test), 300, replace=False)
    for model, spec in lock["models"].items():
        file = directory / spec["estimator_file"]
        if digest(file) != spec["estimator_sha256"]:
            raise ValueError("Frozen estimator hash mismatch")
        heads = joblib.load(file)
        info = heads.predict(question_texts)
        for i, row in enumerate(test):
            forecasts.append({
                "model": model, "dataset": row["dataset"], "question_id": row["question_id"],
                "p_raw": info["raw"][i].tolist(), "p_calibrated": info["posterior"][i].tolist(),
                "p_em": info["direct"][i].tolist(), "predicted_costs": info["cost"][i].tolist(),
            })
        for spec_row in spec["policies"]:
            policy = selector(spec_row)
            chosen = policy.choose(heads, info)
            for i, row in enumerate(test):
                decisions.append({
                    "model": model, "dataset": row["dataset"], "question_id": row["question_id"],
                    "policy": policy.name, "budget": spec_row["budget"],
                    "arm": int(chosen[i]) if chosen.ndim == 1 else None,
                    "weights": chosen[i].tolist() if chosen.ndim == 2 else None,
                })
        if model == lock["config"]["primary_model"]:
            names = {"proposed_bc", "posterior_a", "mba_reward", "mixture", "always_b", "clean_argmax"}
            for spec_row in spec["policies"]:
                policy = selector(spec_row)
                if policy.name not in names or spec_row["budget"] not in (None, lock["config"]["primary_budget"]):
                    continue
                if policy.name in ("always_b", "mixture"):
                    values = [0.0] * 900
                else:
                    for i in timing_sample[:20]:
                        timed_route(heads, policy, question_texts[i])
                    values = []
                    for _ in range(3):
                        for i in timing_sample:
                            start = perf_counter()
                            timed_route(heads, policy, question_texts[i])
                            values.append(1000 * (perf_counter() - start))
                timings.append({"policy": policy.name, "batch_size": 1, "n": len(values),
                                "mean_ms": float(np.mean(values)), "p50_ms": float(np.median(values)),
                                "p95_ms": float(np.quantile(values, 0.95))})
        print(f"{model}: routed {len(test)} questions with frozen policies", flush=True)
    for name, rows in (("routes", decisions), ("predictions", forecasts)):
        pq.write_table(pa.Table.from_pylist(rows), directory / f"{name}.parquet")
    write_csv(directory / "selector_timing.csv", timings)
    write_json(directory / "routing.json", {
        "routed_at_utc": now(), "lock_sha256": digest(directory / "lock.json"),
        "routes_sha256": digest(directory / "routes.parquet"),
        "predictions_sha256": digest(directory / "predictions.parquet"),
        "labels_accessed": False,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("fit", "route", "score"))
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/replay.jsonl.gz")
    parser.add_argument("--stage", choices=("smoke", "pilot", "full"), default="full")
    parser.add_argument("--output", type=Path, default=ROOT / "results/raw/strategy_study/full")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables/strategy_study")
    parser.add_argument("--figures", type=Path, default=ROOT / "results/figures/strategy_study")
    args = parser.parse_args()
    with threadpool_limits(limits=1):
        if args.command == "score":
            from adaptive_rag_extension.study_evaluation import score
            score(args, *load_lock(args))
        else:
            {"fit": fit, "route": route}[args.command](args)


if __name__ == "__main__":
    main()
