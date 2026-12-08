#!/usr/bin/env python3
"""Prepare only official MuSiQue v1.0, then build its complete BM25 corpus."""
import argparse
from itertools import combinations
import json
import os
import random
from pathlib import Path
import shutil
import tarfile
import unicodedata
import zipfile

from _local_m3 import flush_json, now
from _phase2 import (
    CORPUS_COUNT, ES_URL, ES_VERSION, MUSIQUE_DRIVE, MUSIQUE_SHA256, UPSTREAM_SHA, WORK,
    expose_upstream, prompt_set_one, read_jsonl, sha256, upstream_path,
)

SPLITS = ("train", "dev", "test")
QA_ARCHIVE = "processed_data.tar.gz"
RAW_ROOT = WORK / "raw_data/musique"
QA_ROOT = WORK / "processed_data/musique"
PROVENANCE = WORK / "musique_provenance.json"


def copy_member(member, target):
    temporary = target.with_suffix(".partial")
    with temporary.open("wb") as output:
        shutil.copyfileobj(member, output)
    temporary.replace(target)


def extract_raw(archive):
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    raw_hashes = {}
    with zipfile.ZipFile(archive) as source:
        for version in ("ans", "full"):
            for split in SPLITS:
                name = f"musique_{version}_v1.0_{split}.jsonl"
                info = source.getinfo("data/" + name)
                target = RAW_ROOT / name
                if not target.exists() or target.stat().st_size != info.file_size:
                    with source.open(info) as member:
                        copy_member(member, target)
                raw_hashes[name] = sha256(target)
    return raw_hashes


def prepare_qa(upstream):
    QA_ROOT.mkdir(parents=True, exist_ok=True)
    sizes = {}
    with tarfile.open(upstream / QA_ARCHIVE) as source:
        for split, name in (("test", "test_subsampled.jsonl"), ("dev", "dev_500_subsampled.jsonl")):
            with source.extractfile(f"./processed_data/musique/{name}") as member:
                copy_member(member, QA_ROOT / name)
            sizes[split] = {"count": sum(1 for _ in read_jsonl(QA_ROOT / name)), "sha256": sha256(QA_ROOT / name)}
    return sizes


def normalized(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def audit(upstream):
    raw = {
        split: {r["id"]: (r["question"], r.get("answer")) for r in
                read_jsonl(RAW_ROOT / f"musique_ans_v1.0_{split}.jsonl")}
        for split in SPLITS
    }
    texts = {split: {normalized(question) for question, _ in values.values()} for split, values in raw.items()}
    cross = {
        f"{a}_{b}": {"qid": len(raw[a].keys() & raw[b].keys()), "normalized_question": len(texts[a] & texts[b])}
        for a, b in combinations(SPLITS, 2)
    }
    released = list(read_jsonl(QA_ROOT / "test_subsampled.jsonl"))
    released_dev = list(read_jsonl(QA_ROOT / "dev_500_subsampled.jsonl"))
    dev_ids = {r["question_id"] for r in released_dev}
    dev_texts = {normalized(r["question_text"]) for r in released_dev}
    prompts = set(prompt_set_one(upstream))
    released_ids = {r["question_id"] for r in released}
    disagreements = []
    confirmed_gold = 0
    # The released Adaptive-RAG evaluation sets partition the labeled raw MuSiQue dev split.
    for row in released + released_dev:
        raw_question, raw_answer = raw["dev"].get(row["question_id"], (None, None))
        if raw_question != row["question_text"]:
            disagreements.append(row["question_id"])
        if raw_answer is not None:
            confirmed_gold += 1
            if raw_answer != row["answers_objects"][0]["spans"][0]:
                disagreements.append(row["question_id"])
    if disagreements:
        raise ValueError(f"Released test questions or primary answers do not match raw test: {disagreements[:5]}")
    if len(released_ids) != len(released) or len(dev_ids) != len(released_dev):
        raise ValueError("Duplicate questions in the released evaluation subsets")
    counts = {}
    for version in ("ans", "full"):
        counts[version] = {}
        for split in SPLITS:
            rows = list(read_jsonl(RAW_ROOT / f"musique_{version}_v1.0_{split}.jsonl"))
            counts[version][split] = {
                "rows": len(rows),
                "duplicate_ids": len(rows) - len({row["id"] for row in rows}),
            }
    return {
        "counts": counts, "cross_split_overlap": cross,
        "released_raw_source": "musique_ans_v1.0_dev",
        "released_train_overlap": len((dev_ids | released_ids) & raw["train"].keys()),
        "released_dev_test_qid_overlap": len(dev_ids & released_ids),
        "released_dev_test_question_overlap": len(dev_texts & {normalized(r["question_text"]) for r in released}),
        "released_test_raw_test_qid_overlap": len(released_ids & raw["test"].keys()),
        "official_test_prompt_qid_overlap": len(released_ids & prompts),
        "official_test_prompt_question_overlap": len(
            {normalized(r["question_text"]) for r in released} &
            {normalized(values[qid][0]) for values in raw.values() for qid in prompts & values.keys()}
        ),
        "released_raw_dev_mismatches": len(disagreements),
        "released_gold_verifiable_in_raw_dev": confirmed_gold,
    }


def sampling_probe():
    """Check the pinned sampler's order while preserving the released evaluation files."""
    raw_dev = [row["question_id"] for row in read_jsonl(QA_ROOT / "dev.jsonl")]
    test = [row["question_id"] for row in read_jsonl(QA_ROOT / "test_subsampled.jsonl")]
    dev = [row["question_id"] for row in read_jsonl(QA_ROOT / "dev_500_subsampled.jsonl")]
    test_ids = set(test)
    clean_test = random.Random(13370).sample(raw_dev, 500)
    reconstructed_dev = random.Random(13370).sample([qid for qid in raw_dev if qid not in test_ids], 500)
    return {
        "seed": 13370,
        "test_without_legacy_dev_exclusion_overlap": len(test_ids.intersection(clean_test)),
        "test_without_legacy_dev_exclusion_exact_order": test == clean_test,
        "dev_excluding_released_test_overlap": len(set(dev).intersection(reconstructed_dev)),
        "dev_excluding_released_test_exact_order": dev == reconstructed_dev,
    }


def build_index(report):
    from elasticsearch import Elasticsearch
    from elasticsearch.helpers import bulk
    from build_index import make_musique_documents

    es = Elasticsearch(ES_URL, request_timeout=240)
    info = es.info()
    if info["cluster_name"] != "adaptive-rag-phase2" or info["version"]["number"] != ES_VERSION:
        raise ValueError("Expected the isolated Phase 2 Elasticsearch cluster and pinned version.")
    mapping = {
        "_meta": {"archive_sha256": report["archive_sha256"], "upstream": UPSTREAM_SHA},
        "properties": {
            "title": {"type": "text", "analyzer": "english"},
            "paragraph_index": {"type": "integer"},
            "paragraph_text": {"type": "text", "analyzer": "english"},
            "url": {"type": "text", "analyzer": "english"},
            "is_abstract": {"type": "boolean"},
        },
    }
    if not es.indices.exists(index="musique"):
        es.indices.create(index="musique", mappings=mapping)
    current = es.indices.get_mapping(index="musique")["musique"]["mappings"]
    if current.get("_meta") != mapping["_meta"]:
        raise ValueError("Existing MuSiQue index has different provenance.")
    count = es.count(index="musique")["count"]
    if count < CORPUS_COUNT:
        os.chdir(WORK)
        # The upstream generator assigns stable numeric ES IDs in the original six-file order.
        # Index by those IDs so an interrupted build can resume without duplicating documents.
        docs = make_musique_documents("musique")
        bulk(es, ({**doc, "_op_type": "index"} for doc in docs), chunk_size=500, max_retries=2)
        es.indices.refresh(index="musique")
        count = es.count(index="musique")["count"]
    if count != CORPUS_COUNT:
        raise ValueError(f"Index count {count} differs from the official {CORPUS_COUNT}.")
    settings = es.indices.get_settings(index="musique")["musique"]["settings"]["index"]
    return {
        "elasticsearch": info["version"]["number"], "lucene": info["version"]["lucene_version"],
        "count": count, "primary_shards": settings["number_of_shards"],
        "replicas": settings["number_of_replicas"],
        "primary_store_bytes": es.indices.stats(index="musique", metric="store")["_all"]["primaries"]["store"]["size_in_bytes"],
        "english_analysis_probe": [t["token"] for t in es.indices.analyze(
            index="musique", analyzer="english", text="The runners were running through England's forests."
        )["tokens"]],
        "mapping": current,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", action="store_true", help="Write the complete corpus to the local ES cluster.")
    parser.add_argument("--zip", type=Path, default=WORK / "dataset/musique_v1.0.zip")
    args = parser.parse_args()
    source = upstream_path()
    expose_upstream(source)
    from processing_scripts.process_musique import main as upstream_preprocess

    archive = args.zip.resolve()
    archive_digest = sha256(archive)
    if archive_digest != MUSIQUE_SHA256:
        raise ValueError("MuSiQue archive digest does not match the official v1.0 archive.")
    report = {
        "checked_at": now(), "upstream": UPSTREAM_SHA, "source": MUSIQUE_DRIVE,
        "archive_sha256": archive_digest,
        "raw_file_sha256": extract_raw(archive),
        "official_qa_archive_sha256": sha256(source / QA_ARCHIVE),
        "official_subsets": prepare_qa(source),
        "audit": audit(source),
    }
    os.chdir(WORK)
    if not all((QA_ROOT / f"{split}.jsonl").exists() for split in ("train", "dev")):
        upstream_preprocess()
    report["preprocessed_train_dev"] = {
        split: sum(1 for _ in read_jsonl(QA_ROOT / f"{split}.jsonl")) for split in ("train", "dev")
    }
    report["sampling_probe"] = sampling_probe()
    if args.index:
        report["index"] = build_index(report)
    flush_json(PROVENANCE, report)
    print(json.dumps({"audit": report["audit"], "index": report.get("index")}, indent=2))


if __name__ == "__main__":
    main()
