"""Export FLAN-T5-XL replay under the frozen classifier, separated by research role."""
import argparse
from collections import Counter
import json
from pathlib import Path

from _common import ROOT
from _phase2 import prompt_set_one, sha256, upstream_path
from adaptive_rag_extension.io import read_lines, write_json, write_rows
from adaptive_rag_extension.study_data import candidate_pairs, normalized
from colab_rosters import DATASETS, HISTORICAL, protected
from colab_runs import load_routes, verify_adapter


def prepare(cache, upstream):
    counts, groups = Counter(), {}
    for row in read_lines(cache):
        counts[row["llm"]] += 1
        if row["llm"] != "flan_t5_xl":
            continue
        k = (row["dataset"], row["split"], row["question_id"])
        questions = groups.setdefault(k, {})
        if row["strategy"] in questions:
            raise ValueError(f"Duplicate strategy row {k}.")
        questions[row["strategy"]] = row
    if sum(counts.values()) != 54000 or counts["flan_t5_xl"] != 18000 or len(groups) != 6000:
        raise ValueError(f"Expected historical 54,000 records and 6,000 XL questions, got {counts}.")
    for key, rows in groups.items():
        if not (set(rows) == set("ABC") and
                len({r["question"] for r in rows.values()}) == 1 and
                all(r["status"] == "valid" and r["f1"] is not None and r["retrieval_steps"] is not None
                    for r in rows.values())):
            raise ValueError(f"Incomplete or invalid XL triplet: {key}.")
    locks, split_hashes = protected()
    prompt_ids = set().union(*(set(prompt_set_one(upstream, d)) for d in DATASETS))
    observed_test = [next(iter(v.values())) for k, v in groups.items() if k[1] == "test"]
    exclusions = locks + observed_test
    ids = {r["question_id"] for r in exclusions} | prompt_ids
    texts = {normalized(r["question"]) for r in exclusions}
    dev = [v["A"] for k, v in groups.items() if k[1] == "dev_500"]
    clean = [r for r in dev if r["question_id"] not in ids and normalized(r["question"]) not in texts]
    excluded = {("dev_500", r["dataset"], r["question_id"]) for r in dev if r not in clean}
    metadata = {(r["dataset"], r["question_id"]): r for r in exclusions + clean}
    clean_keys = {(r["dataset"], r["question_id"]) for r in clean}
    reviews = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"] for r in
               json.loads((ROOT / "configs/near_duplicate_review.json").read_text())}
    edges = {tuple(sorted((tuple(pair["a"]), tuple(pair["b"])))) for pair in candidate_pairs(list(metadata.values()), .95)}
    edges = {pair for pair in edges if reviews.get(pair, True)}
    edges.update(pair for pair, same in reviews.items() if same and all(k in metadata for k in pair))
    for pair in edges:
        excluded.update(("dev_500", *k) for k in pair if k in clean_keys)
    keep = [(key, v) for key, v in sorted(groups.items()) if (key[1], key[0], key[2]) not in excluded]
    return keep, counts, split_hashes, excluded


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--batch-size", type=int, default=12)
    p.add_argument("--audit-only", action="store_true")
    a = p.parse_args()
    if a.batch_size < 1 or (not a.audit_only and a.adapter is None):
        p.error("Provide a valid batch size and adapter, or use --audit-only.")
    upstream = upstream_path()
    keep, counts, splits, excluded = prepare(a.cache, upstream)
    parts = Counter(key[1] for key, _ in keep)
    report = {"source_kind": "official_flant5xl_offline_replay", "cache_sha256": sha256(a.cache),
              "source_counts": dict(counts), "cohort_counts": dict(parts), "protected_splits": splits,
              "dev_excluded_count": len(excluded), "dev_excluded_keys": sorted(excluded),
              "test_observation": HISTORICAL, "new_independent_test_count": 0,
              "test_used_for_fitting": False,
              "measured_runtime_available": False, "cost_proxy": "retrieval_steps"}
    write_json(a.output / "split_audit.json", report)
    print(dict(parts), "clean Dev / historical Test (no new replay Test)", flush=True)
    if a.audit_only:
        return
    training = verify_adapter(a.adapter)
    by_split = {}
    for split in ("dev_500", "test"):
        items = [v["A"] for k, v in keep if k[1] == split]
        work = a.output / "routes" / split
        protocol = {"cache_sha256": report["cache_sha256"], "split": split, "protected": splits}
        by_split[split] = load_routes(items, a.adapter, training, a.device, a.batch_size, work, protocol)
    for split, filename in (("dev_500", "development_fit.jsonl.gz"), ("test", "historical_test_holdout.jsonl.gz")):
        output = []
        selected = []
        for (d, s, qid), rows in keep:
            if s != split:
                continue
            route = by_split[split][d, qid]
            arms = {label: {k: rows[label][k] for k in
                    ("predicted_answer", "f1", "exact_match", "retrieval_steps", "metric_profile")} for label in "ABC"}
            selected.append({"dataset": d, "strategy": route["argmax"], **arms[route["argmax"]]})
            output.append({"dataset": d, "question_id": qid, "split": s,
                           "observation": HISTORICAL if s == "test" else "official_development_fit",
                           "question": rows["A"]["question"], "gold_answers": rows["A"]["ground_truth_answers"],
                           "classifier": route, "strategies": arms})
        write_rows(a.output / filename, output)
        # Leave historical Test outcomes in the holdout file until Phase 5 locks its policy.
        if split == "dev_500":
            write_rows(a.output / "development_argmax.jsonl", selected)


if __name__ == "__main__":
    main()
