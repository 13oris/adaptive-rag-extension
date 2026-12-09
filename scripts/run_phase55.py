"""Audit Development, freeze revised policies, then compare historical replay."""
import argparse
from collections import Counter
from functools import partial
from pathlib import Path
import subprocess

import numpy as np

from _common import ROOT
from _phase2 import sha256
from _phase5_analysis import BOOTSTRAPS, F1_MARGIN, MIN_STEP_SAVING, SEED, Data, matrix_report, paired_bootstrap, summarize
from _phase5_data import DEVELOPMENT, PHASE45, mps_costs, validate_cohort
from _phase55_analysis import ALPHAS, LAMBDAS, NONTRIVIAL_SHARE, controls, decisions, finalize_routes, matrix_for, nested_development
from _phase55_data import (LIVE, MPS, cohort, grouping, official_dev, overlaps, partition_stats,
                           protected_metadata, route_inputs)
from adaptive_rag_extension.cost_router import ARMS, ZERO_ONE
from adaptive_rag_extension.io import read_json, read_lines, write_csv as csv_output, write_json, write_rows
from colab_runs import load_routes, verify_adapter
from run_phase5 import official_inputs, verify_classifier

BASE = "d71eb34907ae38ddd3643fa52983f50e610c1f16"
OLD_POLICY = ROOT / "configs/phase6_frozen_policy.json"
POLICY = ROOT / "configs/phase5_5_frozen_policy.json"
MPS_INTEROP = ROOT / "configs/phase5_5_sealed_mps_manifest.json"
RESULTS = ROOT / "results/phase5_5"
WORK = ROOT / ".cache-local-m3/phase55"
write_csv = partial(csv_output, lineterminator="\n")


def mps_development():
    dev = MPS.parent / "dev_strategy_results.jsonl"
    rows = [r for r in read_lines(dev) if r["phase4_mode"].startswith("fixed_")]
    totals = {a: {"mean_em": float(np.mean([r["em"] for r in rows if r["selected_strategy"] == a])),
                  "mean_f1": float(np.mean([r["f1"] for r in rows if r["selected_strategy"] == a]))} for a in ARMS}
    return {"scope": "separate_existing_mps_muSiQue_dev", "source_sha256": sha256(dev), "n": len(rows) // 3,
            "strategy_quality": totals, "cost": mps_costs(), "used_for_offline_fit": False}


def audit_inputs(args):
    old = read_json(OLD_POLICY)
    if (sha256(args.cache) != old["source_cache_sha256"] or sha256(LIVE) != old["live_manifest_sha256"]
            or sha256(OLD_POLICY) != OLD_POLICY.with_suffix(".sha256").read_text().split()[0]):
        raise ValueError("The Phase 5 cache, policy or manifest changed.")
    upstream = official_inputs()
    rows = official_dev(args.cache, upstream)
    blocks, hashes = protected_metadata(upstream, args.musique, args.two_wiki)
    if hashes != read_json(args.phase45 / "split_audit.json")["protected_splits"]:
        raise ValueError("Protected Phase 3 hashes differ from the original exclusion audit.")
    links, near = overlaps(rows, blocks)
    parts = cohort(rows, blocks, links, args.phase45)
    if len(parts["phase5_retained"]) != 1707 or any(not parts[k] for k in ("admitted_train", "independent_available")):
        raise ValueError("Unexpected Development eligibility; review the data audit.")
    write_rows(args.work / "train_reuse_roster.jsonl",
               ({f: r[f] for f in ("dataset", "question_id", "question")} for r in parts["admitted_train"]))
    write_rows(args.work / "development_audit_rows.jsonl",
               ({"dataset": r["dataset"], "question_id": r["question_id"],
                 "phase5_exclusion_reasons": {k: v for k, v in links[r["dataset"], r["question_id"]].items()
                                             if k in ("train", "calibration", "test", "validation",
                                                      "historical_official", "prompt")},
                 "all_overlap_reasons": links[r["dataset"], r["question_id"]],
                 "fit_origin": r.get("fit_origin"), "official_successes": r["official_successes"]}
                for r in rows))
    previous = args.phase45 / "development_fit.jsonl.gz"
    if sha256(previous) != old["development_sha256"] or verify_classifier(DEVELOPMENT, args.phase45) != old["classifier"]:
        raise ValueError("The original Phase 5 posteriors changed.")
    kept_path = args.phase45 / "routes" / DEVELOPMENT / "classifier_probabilities.jsonl"
    route_inputs(parts["phase5_retained"], kept_path, "recorded_phase45_mps", old["temperature"])
    if args.action == "freeze":
        train_routes = args.work / "train_routes"
        protocol = read_json(train_routes / "protocol.json")
        if (protocol["adapter"] != old["classifier"]
                or protocol["selection"] != {"roster": sha256(args.work / "train_reuse_roster.jsonl"), "fit_origin": "in_sample"}):
            raise ValueError("Train reuse posterior provenance does not match the locked classifier/roster.")
        route_inputs(parts["admitted_train"], train_routes / "classifier_probabilities.jsonl",
                     f"in_sample_{protocol['device']}", old["temperature"])
    report = {"scope": "official_dev_outcomes_only", "source_cache_sha256": sha256(args.cache),
              "classifier_splits_sha256": hashes, "released_prediction_split_names": ["dev_500", "test"],
              "train_reuse_roster_sha256": sha256(args.work / "train_reuse_roster.jsonl"),
              "question_audit_sha256": sha256(args.work / "development_audit_rows.jsonl"),
              "barriers": {name: {"overlapping_questions": sum(name in v for v in links.values()),
                                  "reason_counts": dict(Counter(reason for v in links.values() for reason in v.get(name, ())))}
                           for name in blocks},
              "groups": {name: partition_stats(data) for name, data in parts.items()},
              "mps_development_auxiliary": mps_development(),
              "protected_evaluation_outputs_read": False,
              "independent_representative_development_found": bool(
                  all(any(r["official_successes"].startswith(a) for r in parts["independent_available"]) for a in ARMS))}
    write_json(RESULTS / "data_audit.json", report)
    return parts, near, blocks, old, report


def classify_train(args):
    path = args.work / "train_reuse_roster.jsonl"
    rows = list(read_lines(path))
    adapter = verify_adapter(args.adapter)
    load_routes(rows, args.adapter, adapter, args.device, args.batch_size, args.work / "train_routes",
                {"roster": sha256(path), "fit_origin": "in_sample"})


def build_mps_manifest(source, meta):
    import hashlib

    locked = read_json(MPS)
    src = sha256(source)
    questions = {(r["dataset"], r["question_id"]): r["question"] for r in meta}
    return {"source_sha256": {"musique_raw_dev": src}, "upstream": locked["upstream"],
            "source_phase4_manifest_sha256": sha256(MPS),
            "questions": [{"dataset": "musique", "question_id": q["question_id"], "source": "musique_raw_dev",
                           "observation": "sealed_mps", "stratum": f"{q['hop_count']}-hop",
                           "question_sha256": hashlib.sha256(questions["musique", q["question_id"]].encode()).hexdigest()}
                          for q in locked["test"]]}


def freeze(args):
    if POLICY.exists():
        raise ValueError("Frozen Phase 5.5 policy already exists.")
    parts, near, blocks, old, audit = audit_inputs(args)
    rows = parts["revised"]
    data = Data(rows)
    groups = grouping(rows, near)
    origins = [r["fit_origin"] for r in rows]
    sweep, selected, predictions, folds, nested = nested_development(data, origins, groups, old["cost"])
    new_loss = matrix_for(data, np.arange(len(rows)))
    routes, scale = finalize_routes(selected, new_loss, old)
    winner = selected["hybrid"]
    comparison = controls(data, predictions[winner["alpha"], winner["lambda"]], old["cost"])
    base_loss = read_json(ROOT / "results/phase5/loss_matrix.json")
    loss = {"order": list(ARMS), "zero_one": ZERO_ONE,
            "phase5_observed_empirical": base_loss["observed_empirical"],
            "phase5_router_empirical": base_loss["empirical"], "phase5_shrinkage": base_loss["shrinkage"],
            "phase5_fit_label_counts": base_loss["label_count"],
            "revised_regret": matrix_report(data, 0)["observed_empirical"],
            "revised_label_counts": dict(zip(ARMS, np.bincount(data.labels, minlength=3).tolist())),
            "revised_observed_exact_hit_labels": audit["groups"]["revised"]["all"]["observed_priority"],
            "revised_empirical_max": scale, "normalized_empirical": routes["revised_empirical"]["loss"],
            "hybrid_alpha": winner["alpha"], "hybrid": routes["hybrid"]["loss"],
            "revised_bootstrap_replicates": BOOTSTRAPS, "revised_bootstrap_seed": SEED}
    ids_to_fold = {i: f for f, (_, validation) in enumerate(folds) for i in validation}
    assignments = args.work / "router_cv_assignments.jsonl"
    write_rows(assignments, ({"dataset": r["dataset"], "question_id": r["question_id"], "group": group,
                              "origin": r["fit_origin"], "outer_fold": ids_to_fold[i]}
                             for i, (r, group) in enumerate(zip(rows, groups))))
    write_json(MPS_INTEROP, build_mps_manifest(args.musique, blocks["mps_test"]))
    frozen = {"schema": 1, "phase5_evaluation_commit": BASE, "phase5_frozen_policy_commit": "c3e3dac5fe502c0be63f8ab1e0e0e03a93ea8c06",
              "phase5_frozen_policy_sha256": sha256(OLD_POLICY), "source_cache_sha256": sha256(args.cache),
              "order": list(ARMS), "tie_break": "A_then_B_then_C", "probability": "raw",
              "classifier": old["classifier"], "temperature": old["temperature"], "cost": old["cost"],
              "cost_unit": "phase5_offline_development_mean_steps_normalized_by_C",
              "live_manifest_sha256": sha256(LIVE), "sealed_mps_manifest_sha256": sha256(MPS_INTEROP),
              "sealed_mps_original_manifest_sha256": sha256(MPS), "router_cv_assignments_sha256": sha256(assignments),
              "train_reuse_posteriors_sha256": sha256(args.work / "train_routes/classifier_probabilities.jsonl"),
              "empirical_scale": scale, "primary": "hybrid", "reference": "raw_argmax",
              "secondary": ["frozen_zero_one_cost", "frozen_empirical_balanced", "revised_empirical",
                            "fixed_A", "fixed_B", "fixed_C", "budget_fixed_mixture", "budget_random",
                            "probability_shuffled", "oracle"],
              "selection": {"outer_folds": 5, "inner_folds": 4, "seed": SEED, "alpha_grid": ALPHAS,
                            "lambda_grid": LAMBDAS, "margin": F1_MARGIN, "min_step_saving": MIN_STEP_SAVING,
                            "min_secondary_share": NONTRIVIAL_SHARE, "fit_cohort_n": len(rows),
                            "population": "router_mixed_includes_classifier_train_reuse",
                            "historical_outcomes_used_for_fitting": False},
              "evaluation": {"datasets_averaged_equally": True, "paired_bootstrap_replicates": BOOTSTRAPS,
                             "historical_step": "official_retrieval_and_generate_step",
                             "live_step": "observed_BM25_retrieval_calls_final_attempt",
                             "live_latency": "paired_reuse_warm_strategy_only",
                             "terminal_failure_quality": 0, "missing_triplet": "reject_incomplete",
                             "live_report_strata": ["new_to_this_study", "previously_observed_offline", "sealed_mps"]},
              "routes": routes, "development_selections": selected, "controls": comparison}
    write_json(RESULTS / "loss_matrices.json", loss)
    write_csv(RESULTS / "alpha_lambda_sweep.csv", sweep)
    write_json(RESULTS / "nested_validation.json", nested)
    write_json(POLICY, frozen)
    POLICY.with_suffix(".sha256").write_text(f"{sha256(POLICY)}  {POLICY.name}\n")
    print("Frozen policy:", sha256(POLICY), "Selections:", selected, flush=True)


def read_frozen(commit):
    full = subprocess.check_output(["git", "rev-parse", f"{commit}^{{commit}}"], text=True).strip()
    for older, newer in ((BASE, full), (full, "HEAD")):
        subprocess.run(["git", "merge-base", "--is-ancestor", older, newer], check=True)
    locked = subprocess.check_output(["git", "show", f"{full}:{POLICY.relative_to(ROOT)}"])
    if locked != POLICY.read_bytes() or sha256(POLICY) != POLICY.with_suffix(".sha256").read_text().split()[0]:
        raise ValueError("Expected committed policy and matching SHA-256.")
    frozen = read_json(POLICY)
    if sha256(OLD_POLICY) != frozen["phase5_frozen_policy_sha256"]:
        raise ValueError("Original policy hash mismatch.")
    return frozen, full


def historical(args):
    frozen, commit = read_frozen(args.policy_commit)
    if sha256(args.cache) != frozen["source_cache_sha256"] or verify_classifier("test", args.phase45) != frozen["classifier"]:
        raise ValueError("Unexpected historical cache/classifier provenance.")
    path = args.phase45 / "historical_test_holdout.jsonl.gz"
    if sha256(path) != read_json(ROOT / "results/phase6/historical_audit.json")["sha256"]:
        raise ValueError("Historical replay input no longer matches Phase 5.")
    rows, audit = validate_cohort(path, official_inputs(), "test", frozen["temperature"])
    data = Data(rows)
    choices = decisions(data, frozen)
    results = [{**r, "latency_seconds": "N/A", "input_tokens": "N/A", "output_tokens": "N/A"}
               for r in summarize(data, choices)]
    import csv

    with (ROOT / "results/phase6/offline_metrics.csv").open() as stream:
        original = {r["policy"]: r for r in csv.DictReader(stream) if r["scope"] == "macro"}
    old = {"raw_argmax": "raw_argmax", "frozen_zero_one_cost": "zero_one_cost", "frozen_empirical_balanced": "balanced"}
    for r in results:
        if r["scope"] == "macro" and r["policy"] in old:
            if any(not np.isclose(r[m], float(original[old[r["policy"]]][m]), atol=1e-12, rtol=0)
                   for m in ("f1", "em", "accuracy", "steps", "regret", "share_A", "share_B", "share_C")):
                raise ValueError("M0–M2 no longer reproduce the Phase 5 measurements.")
    intervals = paired_bootstrap(data, choices)
    for name in ("frozen_zero_one_cost", "budget_fixed_mixture", "budget_random", "probability_shuffled"):
        intervals += paired_bootstrap(data, {p: choices[p] for p in ("hybrid", name)}, reference=name)
    write_csv(RESULTS / "historical_metrics.csv", [r for r in results if r["scope"] in ("macro", "micro")])
    write_csv(RESULTS / "dataset_metrics.csv", [r for r in results if r["scope"] not in ("macro", "micro")])
    write_csv(RESULTS / "bootstrap_results.csv", intervals)
    write_json(RESULTS / "historical_provenance.json",
               {**audit, "scope": "previously_observed_exploratory", "policy_lock_commit": commit,
                "policy_sha256": sha256(POLICY), "independent_test_n": 0, "cuda_inference_run": False,
                "sealed_mps_scored": False, "phase5_metrics_match": True})
    for r in results:
        if r["scope"] == "macro":
            print(r["policy"], r["f1"], r["em"], r["steps"], r["step_saving_rate"],
                  [r[f"share_{a}"] for a in ARMS])


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("audit", "classify-train", "freeze", "historical"))
    p.add_argument("--phase45", type=Path, default=PHASE45)
    p.add_argument("--work", type=Path, default=WORK)
    p.add_argument("--cache", type=Path)
    p.add_argument("--musique", type=Path)
    p.add_argument("--two-wiki", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="mps")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--policy-commit")
    args = p.parse_args()
    if args.action in ("audit", "freeze") and not all((args.cache, args.musique, args.two_wiki)):
        p.error("Audit/freeze need the released cache, MuSiQue Dev file and 2Wiki archive.")
    if args.action == "audit":
        if POLICY.exists():
            p.error("The policy is frozen; preserve its audit outputs.")
        parts, _, _, _, _ = audit_inputs(args)
        print({name: len(items) for name, items in parts.items()})
    elif args.action == "classify-train":
        if not args.adapter or args.batch_size < 1:
            p.error("Classify-train needs the verified LoRA adapter and a valid batch size.")
        classify_train(args)
    elif args.action == "freeze":
        freeze(args)
    elif not args.cache or not args.policy_commit:
        p.error("Historical replay needs the cache and a committed pre-evaluation policy.")
    else:
        historical(args)


if __name__ == "__main__":
    main()
