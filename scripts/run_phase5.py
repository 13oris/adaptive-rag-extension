"""Freeze a Development policy or evaluate the committed policy on historical replay."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import subprocess

import numpy as np

from _common import ROOT
from _phase2 import UPSTREAM_SHA, sha256, upstream_path
from _phase3 import SPLITS
from _phase5_analysis import (BOOTSTRAPS, F1_MARGIN, MIN_STEP_SAVING, SEED, Data, choose, cv,
                              diagnostics, fit_loss, matrix_report, mixed_weights, paired_bootstrap, summarize)
from _phase5_data import (CALIBRATION, DEVELOPMENT, PHASE45, classifier_identity, dev_groups_and_audit,
                          mps_costs, overlap, validate_cohort, vector)
from adaptive_rag_extension.cost_router import ARMS
from adaptive_rag_extension.io import index, read_json, read_lines, write_csv as csv_output, write_json, write_rows
from adaptive_rag_extension.study_data import candidate_pairs, key
from colab_rosters import HISTORICAL, protected
from colab_runs import CLASSIFIER_REPORT, PHASE3_ADAPTER_CONFIG_SHA256

POLICY = ROOT / "configs/phase6_frozen_policy.json"
DEV_RESULTS = ROOT / "results/phase5"
TEST_RESULTS = ROOT / "results/phase6"
BASE = "3d6f64870c726db3a5a424876dfec0886d65b184"
write_csv = partial(csv_output, lineterminator="\n")


def verify_classifier(split, parent):
    identity = classifier_identity(split, parent)
    training = read_json(CLASSIFIER_REPORT)
    expected = {"weights_sha256": training["best_adapter_sha256"],
                "config_sha256": PHASE3_ADAPTER_CONFIG_SHA256, "base_revision": training["base_revision"]}
    if identity != expected:
        raise ValueError("Phase 4.5 posteriors were produced with a different adapter.")
    return identity


def official_inputs():
    upstream = upstream_path()
    released = read_json(ROOT / "data/manifests/sources.json")["archives"]
    for archive in ("processed_data.tar.gz", "predictions.tar.gz"):
        if sha256(upstream / archive) != released[archive]["sha256"]:
            raise ValueError(f"Released archive checksum mismatch: {archive}")
    return upstream


def freeze(args):
    existing = POLICY.exists()
    if existing != args.verify_existing:
        raise ValueError("Use --verify-existing exactly when a frozen policy is already present.")
    source = args.phase45 / "development_fit.jsonl.gz"
    upstream = official_inputs()
    audit = read_json(args.phase45 / "split_audit.json")
    if sha256(args.cache) != audit["cache_sha256"]:
        raise ValueError("The transferred archive differs from the Phase 4.5 source cache.")
    temperature = read_json(CALIBRATION)["temperature"]
    rows, input_audit = validate_cohort(source, upstream, DEVELOPMENT, temperature)
    groups, exclusions = dev_groups_and_audit(rows, upstream, args.phase45)
    identity = verify_classifier(DEVELOPMENT, args.phase45)
    data = Data(rows)
    sweep, folds, predictions, fold_ids = cv(data, groups)
    selected = choose(sweep)
    k = selected["balanced"]["shrinkage"]
    if not k:
        shrink_candidates = [r for r in sweep if r["kind"] == "shrinkage"]
        k = min(shrink_candidates, key=lambda r: (-r["f1"], r["steps"], r["lambda"], r["shrinkage"]))["shrinkage"]
    matrices = matrix_report(data, k)
    costs = {"offline_steps": vector(data.outcomes["steps"]), **mps_costs()}
    costs["offline_steps"]["unit"] = "official_retrieval_and_generate_step"
    costs["mps_tokens"]["unit"] = "total_input_plus_output_tokens"
    costs["mps_latency"]["unit"] = "strategy_end_to_end_seconds_excluding_classification"
    costs["mps_tokens"]["source"] = costs["mps_latency"]["source"] = "Phase 4 paired MuSiQue Development"
    cost = np.array(costs["offline_steps"]["normalized"])
    balanced = selected["balanced"]
    chosen_key = (balanced["kind"], balanced["shrinkage"], balanced["lambda"])
    chosen_actions = data.argmax if chosen_key not in predictions else predictions[chosen_key]
    target = float(data.macro(cost[chosen_actions]))
    mixture = mixed_weights(cost, data.macro(data.outcomes["f1"]), target)
    c_probability = (target - cost[0]) / (cost[2] - cost[0])
    random_weights = [1 - c_probability, 0.0, c_probability]
    report = {**input_audit, **exclusions, "source_cache_sha256": audit["cache_sha256"],
              "classifier": identity, "temperature": temperature,
              "phase45_source_counts": audit["source_counts"],
              "observed_in_prior_official_cache": len(rows), "test_outcomes_accessed": False}
    split_manifest = args.phase45 / "phase5_dev_cv_assignments.jsonl"
    write_rows(split_manifest, ({"dataset": r["dataset"], "question_id": r["question_id"], "fold": int(fold),
                                 "group": group, "silver_label": r["silver"], "silver_source": r["silver_source"]}
                                for r, fold, group in zip(rows, fold_ids, groups)))
    frozen = {"schema": 1, "phase45_commit": BASE, "upstream": UPSTREAM_SHA, "classifier": identity,
              "development_sha256": input_audit["sha256"], "source_cache_sha256": audit["cache_sha256"],
              "development_cv_assignments_sha256": sha256(split_manifest), "temperature": temperature,
              "live_manifest_sha256": sha256(ROOT / "configs/colab/live_test_manifest.json"),
              "selection": {"seed": SEED, "folds": 5, "evaluation": "out_of_fold_dataset_macro",
                            "f1_noninferiority_margin": F1_MARGIN, "minimum_step_saving_rate": MIN_STEP_SAVING,
                            "primary": "balanced", "test_used_for_fitting": False,
                            "balanced_feasible": balanced["kind"] != "raw_argmax"},
              "order": list(ARMS), "cost_unit": "development_mean_step_normalized_by_C",
              "cost": cost.tolist(), "ablation_shrinkage": k,
              "matrices": {"empirical": matrices["empirical"]["matrix"],
                           "shrinkage": {str(strength): fit_loss(data.regret, data.labels, strength)[1].tolist()
                                         for strength in sorted({k} | {r["shrinkage"] for r in selected.values()} - {0})}},
              "policies": selected, "control_seed": SEED + 1,
              "mixture": mixture, "random_weights": random_weights, "mixture_normalized_budget": target,
              "missing_label_columns": matrices["missing_label_columns"],
              "missing_label_routing_value": matrices["missing_label_routing_value"]}
    if existing and (read_json(POLICY) != frozen or sha256(POLICY) != POLICY.with_suffix(".sha256").read_text().split()[0]):
        raise ValueError("Development reproduction differs from the committed policy.")
    write_json(DEV_RESULTS / "data_audit.json", report)
    write_json(DEV_RESULTS / "loss_matrix.json", matrices)
    write_json(DEV_RESULTS / "cost_vectors.json", costs)
    write_csv(DEV_RESULTS / "lambda_sweep.csv", sweep)
    write_csv(DEV_RESULTS / "development_cv_results.csv", folds)
    if not existing:
        write_json(POLICY, frozen)
        POLICY.with_suffix(".sha256").write_text(f"{sha256(POLICY)}  {POLICY.name}\n")
    print(f"Frozen Development policy SHA-256 {sha256(POLICY)}")
    for name, row in selected.items():
        print(name, row["kind"], row["lambda"], f"F1={row['f1']:.6f} Steps={row['steps']:.6f}")
    print("Argmax", sweep[0]["f1"], sweep[0]["steps"], "mixture", mixture)


def verify_commit(commit):
    full = subprocess.check_output(["git", "rev-parse", f"{commit}^{{commit}}"], text=True).strip()
    subprocess.run(["git", "merge-base", "--is-ancestor", full, "HEAD"], check=True)
    subprocess.run(["git", "merge-base", "--is-ancestor", BASE, full], check=True)
    locked = subprocess.check_output(["git", "show", f"{full}:{POLICY.relative_to(ROOT)}"])
    if locked != POLICY.read_bytes() or POLICY.with_suffix(".sha256").read_text().split()[0] != sha256(POLICY):
        raise ValueError("Historical evaluation requires the committed frozen policy and its matching SHA-256.")
    return full


def cross_check_cache(cache, rows):
    fields = ("predicted_answer", "f1", "exact_match", "accuracy", "retrieval_steps", "metric_profile")
    by_question = index(rows, key)
    counts = Counter()
    seen = set()
    for item in read_lines(cache):
        counts[item["llm"]] += 1
        if item["llm"] != "flan_t5_xl" or item["split"] != "test":
            continue
        q = key(item)
        source = by_question[q]
        arm = item["strategy"]
        if (q, arm) in seen or item["status"] != "valid" or item["question"] != source["question"] or (
                item["ground_truth_answers"] != source["gold_answers"]
                or any(item[f] != source["strategies"][arm][f] for f in fields)):
            raise ValueError(f"Historical source-cache mismatch {q}/{arm}.")
        seen.add((q, arm))
    if sum(counts.values()) != 54000 or len(counts) != 3 or set(counts.values()) != {18000} or len(seen) != 9000:
        raise ValueError("Historical cache has incomplete arms or unexpected model counts.")
    return dict(counts)


def near_against(cohort, reference):
    primary_keys = {key(r) for r in cohort}
    reference_keys = {key(r) for r in reference}
    manual = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"]
              for r in read_json(ROOT / "configs/near_duplicate_review.json")}
    metadata = list({key(r): r for r in cohort + reference}.values())
    matches = set()
    confirmed = set()
    for pair in candidate_pairs(metadata, .95):
        a, b = sorted((tuple(pair["a"]), tuple(pair["b"])))
        if a in primary_keys and b in reference_keys or b in primary_keys and a in reference_keys:
            if manual.get((a, b), True):
                matches.add((a, b))
    for (a, b), same in manual.items():
        if same and ((a in primary_keys and b in reference_keys) or (b in primary_keys and a in reference_keys)):
            confirmed.add((a, b))
    return {"threshold": .95, "unresolved_or_confirmed_pairs": len(matches | confirmed),
            "manually_confirmed_pairs": len(confirmed)}


def evaluate(args):
    commit = verify_commit(args.policy_commit)
    frozen = read_json(POLICY)
    if sha256(args.cache) != frozen["source_cache_sha256"]:
        raise ValueError("Historical evaluation must use the same official source cache.")
    upstream = official_inputs()
    dev = args.phase45 / "development_fit.jsonl.gz"
    if sha256(dev) != frozen["development_sha256"] or verify_classifier("test", args.phase45) != frozen["classifier"]:
        raise ValueError("Development hash or Test classifier provenance changed.")
    path = args.phase45 / "historical_test_holdout.jsonl.gz"
    rows, audit = validate_cohort(path, upstream, "test", frozen["temperature"])
    counts = cross_check_cache(args.cache, rows)
    classifier_rows, hashes = protected()
    dev_metadata = list(read_lines(dev))
    dev_overlap = overlap(rows, dev_metadata)
    if dev_overlap["either"] or hashes != read_json(DEV_RESULTS / "data_audit.json")["protected_split_sha256"]:
        raise ValueError("Historical cohort overlaps fitting data or protected hashes changed.")
    data = Data(rows)
    decisions = diagnostics(data, frozen)
    metrics = [{**r, "latency_seconds": "N/A", "input_tokens": "N/A", "output_tokens": "N/A"}
               for r in summarize(data, decisions)]
    write_csv(TEST_RESULTS / "offline_metrics.csv", [r for r in metrics if r["scope"] in ("macro", "micro")])
    write_csv(TEST_RESULTS / "offline_dataset_metrics.csv", [r for r in metrics if r["scope"] not in ("macro", "micro")])
    write_csv(TEST_RESULTS / "ablation_summary.csv", [r for r in metrics if r["scope"] == "macro"])
    intervals = paired_bootstrap(data, decisions)
    intervals += paired_bootstrap(data, {"balanced": decisions["balanced"],
                                         "budget_fixed_mixture": decisions["budget_fixed_mixture"]},
                                  reference="budget_fixed_mixture")
    write_csv(TEST_RESULTS / "bootstrap_results.csv", intervals)
    transition = np.zeros((3, 3), dtype=int)
    np.add.at(transition, (data.argmax, decisions["balanced"]), 1)
    write_csv(TEST_RESULTS / "strategy_transition.csv",
              [{"argmax": a, **dict(zip(ARMS, transition[i]))} for i, a in enumerate(ARMS)])
    write_json(TEST_RESULTS / "historical_audit.json",
               {**audit, "scope": HISTORICAL, "freeze_git_commit": commit, "policy_sha256": sha256(POLICY),
                "source_cache_sha256": sha256(args.cache), "source_counts": counts, "datasets": dict(Counter(data.datasets)),
                "class_distribution": {d: dict(zip(ARMS, np.bincount(data.labels[ids], minlength=3).tolist()))
                                       for d, ids in data.indices.items()},
                "classifier_overlap": overlap(rows, classifier_rows), "development_overlap": dev_overlap,
                "classifier_overlap_by_split": {s: overlap(rows, list(read_lines(SPLITS / f"{s}.jsonl"))) for s in hashes},
                "classifier_near_duplicates": near_against(rows, classifier_rows),
                "official_all_wrong_binary_fallback": dict(Counter(r["dataset"] for r in rows
                                                                  if r["silver_source"] == "dataset_binary_fallback")),
                "all_f1_zero": int((data.outcomes["f1"].max(axis=1) == 0).sum()),
                "historical_observed_n": len(rows), "independent_test_n": 0, "latency": "N/A", "tokens": "N/A",
                "bootstrap_replicates": BOOTSTRAPS})
    write_rows(args.phase45 / "phase6_historical_question_routes.jsonl.gz",
               ({"dataset": q["dataset"], "question_id": q["question_id"], "observation": q["observation"],
                 "silver": q["silver"], "raw": q["raw"], "calibrated": q["calibrated"],
                 "decisions": {p: ARMS[a[i]] if a.ndim == 1 else a[i].tolist() for p, a in decisions.items()}}
                for i, q in enumerate(rows)))
    for item in metrics:
        if item["scope"] == "macro" and item["policy"] in ("raw_argmax", "balanced", "budget_fixed_mixture"):
            print(item)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("freeze", "evaluate"))
    p.add_argument("--cache", type=Path, required=True, help="Full transferred official replay.jsonl.gz")
    p.add_argument("--phase45", type=Path, default=PHASE45)
    p.add_argument("--verify-existing", action="store_true", help="Recompute Dev and verify the frozen policy without replacing it.")
    p.add_argument("--policy-commit", help="Commit recording the frozen policy, required for historical evaluation.")
    a = p.parse_args()
    if a.action == "freeze":
        freeze(a)
    elif a.policy_commit:
        evaluate(a)
    else:
        p.error("Historical evaluation requires --policy-commit.")


if __name__ == "__main__":
    main()
