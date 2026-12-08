"""Score the validation-defined A/C boundary vertex as a secondary sensitivity check."""
import argparse
import hashlib
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from threadpoolctl import threadpool_limits

from _common import ROOT
from adaptive_rag_extension.io import digest, read_json, write_csv, write_json
from adaptive_rag_extension.study_data import load_outcomes, key, arrays
from adaptive_rag_extension.study_policy import realized
from adaptive_rag_extension.study_statistics import paired_bootstrap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=ROOT / "data/processed/replay.jsonl.gz")
    parser.add_argument("--study", type=Path, default=ROOT / "results/raw/strategy_study/full")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables/strategy_study")
    args = parser.parse_args()
    lock_file = args.study / "lock.json"
    lock = read_json(lock_file)
    if digest(args.cache) != lock["cache_sha256"] or digest(args.study / "split.json") != lock["split_sha256"]:
        raise ValueError("Cache or split hash mismatch")
    if digest(args.study / "routes.parquet") != read_json(args.study / "routing.json")["routes_sha256"]:
        raise ValueError("Frozen routes changed")
    cap = lock["config"]["primary_budget"]
    weights = {}
    for model, spec in lock["models"].items():
        cost = next(row["validation_steps"] for row in spec["policies"] if row["name"] == "always_c")
        c = min(1.0, cap / cost)
        weights[model] = [1 - c, 0.0, c]
    write_json(args.tables / "random_ac_sensitivity_lock.json", {
        "evaluated_after_main_test": True, "bound_to_main_lock_sha256": digest(lock_file),
        "coefficients_from_locked_validation_only": weights, "cap": cap,
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
    })
    test = [r for r in read_json(args.study / "split.json") if r["assigned"] == "test"]
    pools = load_outcomes(args.cache, test, weights)
    main = {}
    for row in pq.read_table(args.study / "routes.parquet").to_pylist():
        if row["policy"] == "proposed_bc" and row["budget"] == cap:
            main[(row["model"], *key(row))] = row["arm"]
    rows = []
    for model, w in weights.items():
        y = arrays(pools[model], test)
        proposed = np.array([main[model, *key(r)] for r in test])
        uniform = np.array([int.from_bytes(hashlib.sha256(f"42:{key(r)}".encode()).digest()[:8], "big") / 2**64
                            for r in test])
        for label, choices in (("expected", np.broadcast_to(w, (len(test), 3))),
                               ("fixed_hash_draw", np.where(uniform < w[0], 0, 2))):
            differences = np.column_stack([realized(proposed, y[m]) - realized(choices, y[m])
                                           for m in ("exact_match", "f1", "retrieval_steps")])
            intervals = np.quantile(paired_bootstrap(differences, test, 10000, 42), [.025, .975], axis=0)
            row = {"model": model, "comparison": label, "budget": cap, "probability_a": w[0],
                   "probability_c": w[2], "n": len(test)}
            for i, metric in enumerate(("exact_match", "f1", "retrieval_steps")):
                row.update({metric: float(realized(choices, y[metric]).mean()),
                            f"proposed_minus_{metric}": float(differences[:, i].mean()),
                            f"ci95_low_{metric}": float(intervals[0, i]), f"ci95_high_{metric}": float(intervals[1, i])})
            rows.append({**row, "budget_violation": max(0.0, row["retrieval_steps"] - cap)})
    write_csv(args.tables / "random_ac_sensitivity.csv", rows)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
