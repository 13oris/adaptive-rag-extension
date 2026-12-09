"""Freeze live cohorts from pinned QA material and keep historical replay separate."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import tarfile
import zipfile

from _common import ROOT
from _phase2 import prompt_set_one, read_jsonl, sha256, upstream_path
from _phase3 import DATASETS, SPLITS
from adaptive_rag_extension.io import read_lines, write_json
from adaptive_rag_extension.study_data import candidate_pairs, normalized

SEED = 13370
CONFIG = ROOT / "configs/colab"
PHASE4 = ROOT / "results/phase4"
HISTORICAL = "previously_observed_offline"
NEW = "new_to_this_study"


def official(upstream):
    rows = {}
    with tarfile.open(upstream / "processed_data.tar.gz") as archive:
        for d in DATASETS:
            for split, name in (("test", "test_subsampled"), ("dev_500", "dev_500_subsampled")):
                with archive.extractfile(f"./processed_data/{d}/{name}.jsonl") as data:
                    rows[d, split] = [json.loads(line) for line in data if line.strip()]
    return rows


def raw_two_wiki(path):
    with zipfile.ZipFile(path) as archive, archive.open("data_ids/dev.json") as stream:
        for row in json.load(stream):
            yield {"question_id": row["_id"], "question_text": row["question"], "type": row.get("type"),
                   "answers_objects": [{"number": "", "date": {"day": "", "month": "", "year": ""},
                                        "spans": [row["answer"]]}], "contexts": []}


def text_hash(row):
    return hashlib.sha256(row["question_text"].encode()).hexdigest()


def source_rows(source, dataset, archives, musique, two_wiki):
    if source == "released_test":
        return archives[dataset, "test"]
    if source == "musique_raw_dev":
        if musique is None:
            raise ValueError("Supply the Phase 2 processed MuSiQue raw dev file.")
        return read_jsonl(musique)
    if source == "2wiki_raw_dev":
        if two_wiki is None:
            raise ValueError("Supply the official 2Wiki archive.")
        return raw_two_wiki(two_wiki)
    raise ValueError(f"Unknown cohort source {source}.")


def stratum(d, row):
    if d == "musique":
        return row["question_id"].split("hop", 1)[0] + "-hop"
    for k in ("level", "type", "simplified_answer_type", "answer_type"):
        if row.get(k):
            return str(row[k])
    return "unavailable"


def select_balanced(pool, n, rng):
    groups = defaultdict(list)
    for item in sorted(pool, key=lambda r: r["question_id"]):
        groups[item["stratum"]].append(item)
    buckets = [groups[k] for k in sorted(groups)]
    for bucket in buckets:
        rng.shuffle(bucket)
    result = []
    while buckets and len(result) < n:
        for bucket in buckets:
            if len(result) < n:
                result.append(bucket.pop())
        buckets = [b for b in buckets if b]
    return result


def as_metadata(d, row):
    return {"dataset": d, "question_id": row["question_id"], "question": row["question_text"]}


def protected():
    audit = json.loads((SPLITS / "audit.json").read_text())
    rows = []
    for name, signature in audit["locked_split_sha256"].items():
        path = SPLITS / f"{name}.jsonl"
        if sha256(path) != signature:
            raise ValueError(f"Modified classifier split: {name}")
        rows.extend(read_jsonl(path))
    return rows, audit["locked_split_sha256"]


def freeze(upstream, musique, two_wiki, replay, output):
    archived = official(upstream)
    locks, split_hashes = protected()
    replay_ids = {(r["dataset"], r["question_id"]) for r in read_lines(replay)}
    official_ids = {(d, r["question_id"]) for (d, _), rows in archived.items() for r in rows}
    if replay_ids != official_ids:
        raise ValueError("The earlier study cache and official QA roster differ.")
    phase4 = json.loads((PHASE4 / "split_manifest.json").read_text())
    qa4 = {r["question_id"] for section in ("development", "test") for r in phase4[section]}
    smoke = set(json.loads((ROOT / "results/phase2/smoke_test_run.json").read_text())["selected_qids"])
    smoke.update(json.loads((ROOT / "results/phase3/argmax/classification/run.json").read_text())["end_to_end_qa_roster"])
    validation_runs = [r for r in read_jsonl(PHASE4 / "dev_strategy_results.jsonl") if r["phase4_mode"] == "fixed_A"]
    if {r["qid"] for r in validation_runs} != {r["question_id"] for r in phase4["development"]}:
        raise ValueError("Phase 4 benchmark and roster differ.")
    prior_rows = [as_metadata("musique", r) for r in read_jsonl(musique) if r["question_id"] in qa4]
    prompt_ids = set().union(*(set(prompt_set_one(upstream, d)) for d in DATASETS))
    protected_ids = {r["question_id"] for r in locks} | qa4 | smoke | prompt_ids
    archive_metadata = [as_metadata(d, r) for (d, _), rows in archived.items() for r in rows]
    known = locks + prior_rows + [r for r in archive_metadata if r["question_id"] in smoke | prompt_ids]
    known_texts = {normalized(r["question"]) for r in known}
    history_texts = {normalized(r["question"]) for r in archive_metadata}
    rng = random.Random(SEED)
    chosen, audit, seen_texts, seen_ids = [], {}, set(), set()
    reviews = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"] for r in
               json.loads((ROOT / "configs/near_duplicate_review.json").read_text())}
    for d in DATASETS:
        first = {"musique": "musique_raw_dev", "2wikimultihopqa": "2wiki_raw_dev"}.get(d)
        sources = ([first] if first else []) + ["released_test"]
        selected = []
        audit[d] = {}
        for source in sources:
            pools, original, texts = [], {}, set()
            for row in source_rows(source, d, archived, musique, two_wiki):
                qid, q = row["question_id"], normalized(row["question_text"])
                historic = (d, qid) in replay_ids or q in history_texts
                if (qid in protected_ids or q in known_texts or qid in seen_ids or q in seen_texts or
                    q in texts or qid in original or (source != "released_test" and historic)):
                    continue
                texts.add(q)
                original[qid] = row
                pools.append({"question_id": qid, "dataset": d, "source": source,
                              "observation": HISTORICAL if historic else NEW, "stratum": stratum(d, row),
                              "question_sha256": text_hash(row)})
            shortlist = select_balanced(pools, min(len(pools), 250), rng)
            candidates = [as_metadata(d, original[r["question_id"]]) for r in shortlist]
            barriers = known + ([r for r in archive_metadata if r["dataset"] == d] if source != "released_test" else [])
            keyed = {(r["dataset"], r["question_id"]): r for r in barriers + candidates}
            target = {(d, r["question_id"]) for r in candidates}
            near = set()
            pairs = candidate_pairs(list(keyed.values()), .95)
            for pair in pairs:
                ids = tuple(sorted((tuple(pair["a"]), tuple(pair["b"]))))
                if reviews.get(ids, True):
                    near.update(target.intersection(ids))
            for ids, same in reviews.items():
                if same and all(part in keyed for part in ids):
                    near.update(target.intersection(ids))
            clean = [r for r in shortlist if (d, r["question_id"]) not in near]
            add = select_balanced(clean, 50 - len(selected), rng)
            selected.extend(add)
            seen_ids.update(r["question_id"] for r in add)
            seen_texts.update(normalized(original[r["question_id"]]["question_text"]) for r in add)
            known.extend(as_metadata(d, original[r["question_id"]]) for r in add)
            audit[d][source] = {"eligible_exact": len(pools), "near_screened": len(shortlist),
                                "near_excluded": len(near), "chosen": len(add)}
            if len(selected) == 50:
                break
        if len(selected) != 50:
            raise ValueError(f"Less than 50 screened questions for {d}.")
        chosen.extend(selected)
    frozen = {
        "upstream": "0c88670af8707667eb5c1163151bb5ce61b14acb",
        "seed": SEED, "threshold": .95, "selection": "balanced prefix within available hop/type strata",
        "counts": dict(Counter(row["observation"] for row in chosen)),
        "source_sha256": {"released_test": sha256(upstream / "processed_data.tar.gz"),
                          "musique_raw_dev": sha256(musique), "2wiki_raw_dev": sha256(two_wiki)},
        "historical_cache_sha256": sha256(replay), "classifier_split_sha256": split_hashes,
        "phase4_manifest_sha256": sha256(PHASE4 / "split_manifest.json"),
        "audit": audit, "questions": chosen,
    }
    if output.exists():
        raise FileExistsError(output)
    write_json(output, frozen)
    print(frozen["counts"], len(chosen), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--musique", type=Path, required=True)
    p.add_argument("--two-wiki", type=Path, required=True)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--output", type=Path, default=CONFIG / "live_test_manifest.json")
    args = p.parse_args()
    freeze(upstream_path(), args.musique, args.two_wiki, args.replay, args.output)
