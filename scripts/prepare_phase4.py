#!/usr/bin/env python3
"""Lock two hop-balanced rosters from the labeled, previously unused MuSiQue pool."""
import argparse
from collections import Counter
import json
from pathlib import Path
import random

from _local_m3 import ROOT, flush_json, now
from _phase2 import WORK, prompt_set_one, read_jsonl, sha256, upstream_path
from _phase3 import NEAR_THRESHOLD, RESULTS, SEED, SPLITS
from adaptive_rag_extension.study_data import candidate_pairs, key, normalized

PHASE4 = RESULTS.parent / "phase4"
SOURCE = WORK / "processed_data/musique/dev.jsonl"


def build_manifest(output):
    upstream = upstream_path()
    phase3 = json.loads((SPLITS / "audit.json").read_text())
    known = []
    for part, digest in phase3["locked_split_sha256"].items():
        path = SPLITS / f"{part}.jsonl"
        if sha256(path) != digest:
            raise ValueError(f"Phase 3 {part} changed")
        known.extend(read_jsonl(path))
    known.extend(read_jsonl(SPLITS / "excluded_final_qa.jsonl"))
    prior_dev = SOURCE.with_name("dev_500_subsampled.jsonl")
    known.extend({"dataset": "musique", "question_id": r["question_id"], "question": r["question_text"]}
                 for r in read_jsonl(prior_dev))
    known_ids = {item["question_id"] for item in known} | set(prompt_set_one(upstream))
    known_ids.update(json.loads((RESULTS.parent / "phase2/smoke_test_run.json").read_text())["selected_qids"])
    known_ids.update(json.loads((RESULTS / "argmax/classification/run.json").read_text())["end_to_end_qa_roster"])
    known_texts = {normalized(item["question"]) for item in known}
    candidates, counts = [], Counter()
    for row in read_jsonl(SOURCE):
        qid, q = row["question_id"], row["question_text"]
        if qid in known_ids or normalized(q) in known_texts:
            counts["known_exact"] += 1
            continue
        candidates.append({"dataset": "musique", "question_id": qid, "question": q})
    reviewed = json.loads((ROOT / "configs/near_duplicate_review.json").read_text())
    reviewed_pairs = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"] for r in reviewed}
    all_items = {key(item): item for item in [*known, *candidates]}
    cand_keys = {key(item) for item in candidates}
    excluded = set()
    pairs = candidate_pairs(list(all_items.values()), NEAR_THRESHOLD)
    pairs = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))) for r in pairs}
    pairs = {p for p in pairs if reviewed_pairs.get(p, True)}
    pairs.update(p for p, yes in reviewed_pairs.items() if yes and all(k in all_items for k in p))
    for pair in pairs:
        excluded.update(cand_keys.intersection(pair))
    counts["known_or_candidate_near"] = len(excluded)
    eligible = {i: [] for i in (2, 3, 4)}
    seen = set()
    for item in sorted(candidates, key=key):
        if key(item) in excluded:
            continue
        question = normalized(item["question"])
        if question in seen:
            counts["candidate_exact_duplicate"] += 1
            continue
        seen.add(question)
        qid = item["question_id"]
        hops = int(qid.split("hop", 1)[0])
        eligible[hops].append({"question_id": qid, "hop_count": hops})
    rng = random.Random(SEED)
    pools = {h: rng.sample(eligible[h], 20) for h in eligible}
    dev = [pools[h][i] for i in range(10) for h in pools]
    test = [pools[h][i] for i in range(10, 20) for h in pools]
    assert len({r["question_id"] for r in dev + test}) == 60
    assert not known_ids.intersection(r["question_id"] for r in dev + test)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    flush_json(output, {
        "created": now(), "seed": SEED, "dataset": "MuSiQue v1.0 answerable labeled raw dev",
        "upstream": phase3["upstream"], "source_file": SOURCE.name, "source_sha256": sha256(SOURCE),
        "excludes": ["all Phase 3 classifier splits", "official Adaptive-RAG QA test rosters",
                     "Adaptive-RAG MuSiQue development 500 (used in earlier replay)",
                     "phase2/3 smoke", "MuSiQue prompt set 1"],
        "excluded_counts": dict(counts), "near_threshold": NEAR_THRESHOLD,
        "eligible_by_hop": {h: len(pool) for h, pool in eligible.items()},
        "development": dev, "test": test, "test_evaluation": "locked; never scored in Phase 4",
        "pilot_development_count": 10,
    })
    print(json.dumps({"eligible_by_hop": {h: len(pool) for h, pool in eligible.items()}, "excluded": dict(counts)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PHASE4 / "split_manifest.json")
    build_manifest(parser.parse_args().output)
