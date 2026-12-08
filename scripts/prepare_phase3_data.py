#!/usr/bin/env python3
"""Lock leakage-screened classifier data from the official Adaptive-RAG archives."""
import argparse
from collections import Counter, defaultdict
import hashlib
import io
from itertools import combinations
import json
from pathlib import Path
import tarfile

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

from _local_m3 import ROOT, flush_json, now
from _phase2 import UPSTREAM_SHA, sha256, upstream_path
from _phase3 import DATASETS, GENERATOR, LABELS, NEAR_THRESHOLD, RESULTS, SEED, SPLITS, write_jsonl
from adaptive_rag_extension.study_data import candidate_pairs, key, normalized

PREFIX = "./classifier/data/musique_hotpot_wiki2_nq_tqa_sqd/"


def load_sources(upstream):
    files = {
        "silver_train": f"{GENERATOR}/silver/train.json",
        "silver_official_validation": f"{GENERATOR}/silver/valid.json",
        "binary_train": "binary/total_data_train.json",
        "combined_train": f"{GENERATOR}/binary_silver/train.json",
        "release_predict": "predict.json",
    }
    sources, hashes = {}, {}
    with tarfile.open(upstream / "data.tar.gz") as archive:
        for name, filename in files.items():
            with archive.extractfile(PREFIX + filename) as member:
                payload = member.read()
            hashes[name] = hashlib.sha256(payload).hexdigest()
            sources[name] = [
                {"dataset": row.get("dataset_name"), "question_id": row.get("id"),
                 "question": row.get("question"), "label": row.get("answer"), "source": name}
                for row in json.loads(payload)
            ]
    with tarfile.open(upstream / "processed_data.tar.gz") as archive:
        final_qa = []
        for dataset in DATASETS:
            with archive.extractfile(f"./processed_data/{dataset}/test_subsampled.jsonl") as member:
                for line in io.TextIOWrapper(member, encoding="utf-8"):
                    row = json.loads(line)
                    final_qa.append({"dataset": dataset, "question_id": row["question_id"],
                                     "question": row["question_text"], "source": "final_qa"})
    # Include both independently packaged final rosters in the exclusion gate.
    paired = {key(row): normalized(row["question"]) for row in final_qa}
    release = {key(row): normalized(row["question"]) for row in sources["release_predict"]}
    if len(paired) != 3000 or len(release) != 3000 or paired != release:
        raise ValueError("Released QA test and classifier prediction rosters disagree.")
    return sources, hashes, final_qa


def signature(row):
    return row["dataset"], row["question_id"], row["question"], row["label"]


def source_counts(rows):
    counts = defaultdict(Counter)
    for row in rows:
        counts[row["dataset"]][row["label"]] += 1
    return {
        "rows": len(rows),
        "by_dataset_and_label": {name: dict(sorted(values.items())) for name, values in sorted(counts.items())},
        "repeated_raw_ids": len(rows) - len({row["question_id"] for row in rows}),
        "repeated_exact_normalized_questions": len(rows) - len({normalized(row["question"]) for row in rows}),
    }


def components(items, pairs, *, exact):
    parent = list(range(len(items)))

    def root(index):
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def link(a, b):
        a, b = sorted((root(a), root(b)))
        parent[b] = a

    if exact:
        for get in (lambda row: row["question_id"], lambda row: normalized(row["question"])):
            history = {}
            for index, row in enumerate(items):
                link(index, history.setdefault(get(row), index))
    for a, b in pairs:
        link(a, b)
    groups = defaultdict(list)
    for index, row in enumerate(items):
        groups[root(index)].append(row)
    return list(groups.values())


def prepare(sources, final_qa):
    sources_checked = ("binary_train", "silver_train", "silver_official_validation", "combined_train")
    audits, bad_rows = {}, []
    for source in sources_checked:
        valid = []
        for row in sources[source]:
            if (row["dataset"] not in DATASETS or not isinstance(row["question_id"], str)
                    or not row["question_id"] or not isinstance(row["question"], str)
                    or not normalized(row["question"]) or row["label"] not in tuple(LABELS)):
                bad_rows.append({"source": source, "qid": row["question_id"]})
            else:
                valid.append(row)
        audits[source] = source_counts(valid)
    if bad_rows:
        raise ValueError(f"Invalid question or label records: {bad_rows}")

    binary = Counter(map(signature, sources["binary_train"]))
    silver = Counter(map(signature, sources["silver_train"]))
    if Counter(map(signature, sources["combined_train"])) != binary + silver:
        raise ValueError("Published combined pool does not match the two official source pools.")
    training = [{**row, "provenance": [name for name, source in (("binary", binary), ("silver_xl", silver))
                                       if signature(row) in source]}
                for row in sources["combined_train"]]
    qa_ids = {row["question_id"] for row in final_qa}
    qa_texts = {normalized(row["question"]) for row in final_qa}
    valid_silver = sources["silver_official_validation"]
    overlap = {
        "official_silver_validation_qid": sum(row["question_id"] in qa_ids for row in valid_silver),
        "official_silver_validation_normalized_question": sum(
            normalized(row["question"]) in qa_texts for row in valid_silver),
    }
    exact_candidates = [row for row in training
                        if row["question_id"] not in qa_ids and normalized(row["question"]) not in qa_texts]
    exact_groups = components(exact_candidates, [], exact=True)
    conflicts = [group for group in exact_groups if len({row["label"] for row in group}) != 1]
    unique = []
    for group in exact_groups:
        if len({r["label"] for r in group}) == 1:
            canonical = min(group, key=key)
            unique.append({**canonical, "provenance": sorted({p for row in group for p in row["provenance"]})})

    all_rows = [*sorted(unique, key=key), *sorted(final_qa, key=key)]
    lookup = {key(row): i for i, row in enumerate(all_rows)}
    reviews = json.loads((ROOT / "configs/near_duplicate_review.json").read_text())
    reviewed = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"] for r in reviews}
    edges = {
        tuple(sorted((tuple(r["a"]), tuple(r["b"]))))
        for r in candidate_pairs(all_rows, NEAR_THRESHOLD)
        if reviewed.get(tuple(sorted((tuple(r["a"]), tuple(r["b"])))), True)
    }
    edges.update(pair for pair, same in reviewed.items() if same and all(part in lookup for part in pair))
    groups = components(all_rows, [(lookup[a], lookup[b]) for a, b in sorted(edges)], exact=True)
    clean, near_excluded = [], []
    for group in groups:
        if any(row["source"] == "final_qa" for row in group):
            near_excluded.extend(row for row in group if row["source"] != "final_qa")
            continue
        group_id = hashlib.sha256(json.dumps(sorted(key(row) for row in group)).encode()).hexdigest()[:20]
        clean.extend({**row, "group": group_id, "normalized_question": normalized(row["question"])} for row in group)
    clean.sort(key=key)
    stratify = [f"{row['dataset']}/{row['label']}" for row in clean]
    folds = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=SEED)
    split_map = defaultdict(list)
    for i, (_, indices) in enumerate(folds.split(np.zeros(len(clean)), stratify, [r["group"] for r in clean])):
        split_map[("validation", "calibration", "test")[i] if i < 3 else "train"].extend(
            clean[index] for index in indices
        )
    for left, right in combinations(split_map, 2):
        for field in ("question_id", "normalized_question", "group"):
            if {r[field] for r in split_map[left]} & {r[field] for r in split_map[right]}:
                raise ValueError(f"Leakage between {left} and {right}: {field}")
    for rows in split_map.values():
        rows.sort(key=key)
        if {r["question_id"] for r in rows} & qa_ids or {r["normalized_question"] for r in rows} & qa_texts:
            raise ValueError("Final QA exclusion audit failed.")
        if {r["dataset"] for r in rows} != set(DATASETS) or {r["label"] for r in rows} != set(LABELS):
            raise ValueError("Missing dataset or class in a locked fold.")
    overlap.update(
        excluded_final_exact=len(training) - len(exact_candidates), exact_groups=len(exact_groups),
        excluded_exact_label_conflict=sum(map(len, conflicts)), collapsed_same_label_duplicates=(
            len(exact_candidates) - sum(map(len, conflicts)) - len(unique)
        ), excluded_final_near=len(near_excluded), near_edges=len(edges),
    )
    return split_map, audits, overlap


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "data_audit.json")
    args = parser.parse_args()
    upstream = upstream_path()
    sources, hashes, final_qa = load_sources(upstream)
    splits, audits, overlaps = prepare(sources, final_qa)
    for name, rows in splits.items():
        write_jsonl(SPLITS / f"{name}.jsonl", rows)
    write_jsonl(SPLITS / "excluded_final_qa.jsonl", final_qa)
    report = {
        "checked_at": now(), "upstream": UPSTREAM_SHA, "generator_labels": GENERATOR,
        "dataset_archive_sha256": sha256(upstream / "data.tar.gz"),
        "official_qa_archive_sha256": sha256(upstream / "processed_data.tar.gz"),
        "official_members_sha256": hashes,
        "final_qa_rows_excluded_by_roster": len(final_qa),
        "seed": SEED, "near_threshold": NEAR_THRESHOLD,
        "fold_policy": {"validation": 0, "calibration": 1, "test": 2, "train": [3, 4, 5, 6, 7, 8, 9]},
        "invalid_source_rows": 0, "source_counts": audits, "overlap_checks": overlaps,
        "split_counts": {name: source_counts(rows) for name, rows in splits.items()},
        "locked_split_sha256": {name: sha256(SPLITS / f"{name}.jsonl") for name in splits},
    }
    flush_json(SPLITS / "audit.json", report)
    flush_json(args.output, report)
    print(json.dumps({"splits": {n: len(r) for n, r in splits.items()}, "overlap": overlaps}, indent=2))


if __name__ == "__main__":
    main()
