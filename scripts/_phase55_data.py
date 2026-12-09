"""Audit and widen the Development roster using only eligible classifier Train overlap."""
from collections import Counter, defaultdict
import gzip
import hashlib
import json
import re

import numpy as np

from _common import ROOT
from _phase2 import prompt_set_one, sha256
from _phase3 import DATASETS, SPLITS
from _phase5_data import DEVELOPMENT, official_roster, original_labels
from adaptive_rag_extension.cost_router import ARMS, calibrated, probabilities
from adaptive_rag_extension.io import index, read_json, read_lines
from adaptive_rag_extension.metrics import SINGLE
from adaptive_rag_extension.study_data import candidate_pairs, key, normalized
from colab_rosters import CONFIG, PHASE4, raw_two_wiki

LIVE = CONFIG / "live_test_manifest.json"
MPS = PHASE4 / "split_manifest.json"
QUOTED_DEV = re.compile(rb'"split"\s*:\s*"dev_500"')
QUOTED_XL = re.compile(rb'"llm"\s*:\s*"flan_t5_xl"')


def official_dev(cache, upstream):
    """Decode Dev XL records only. Historical bytes are traversed to find Dev lines."""
    groups = defaultdict(dict)
    with gzip.open(cache, "rb") as source:
        for line in source:
            if not (QUOTED_DEV.search(line) and QUOTED_XL.search(line)):
                continue
            row = json.loads(line)
            if row["split"] != DEVELOPMENT or row["llm"] != "flan_t5_xl":
                continue
            q, arm = key(row), row["strategy"]
            if (arm in groups[q] or row["status"] != "valid" or arm not in tuple(ARMS)
                    or not 0 <= row["f1"] <= 1 or row["exact_match"] not in (0, 1)):
                raise ValueError(f"Unexpected Development outcome: {q}/{arm}")
            groups[q][arm] = row
    manifest = index(official_roster(upstream, DEVELOPMENT), key)
    if set(groups) != set(manifest) or len(groups) != 3000:
        raise ValueError("Expected the 3,000 official Development keys.")
    silver = original_labels(upstream, DEVELOPMENT)
    result = []
    for q, meta in sorted(manifest.items()):
        outcomes = groups[q]
        if set(outcomes) != set(ARMS) or any(r["question"] != meta["question"] for r in outcomes.values()):
            raise ValueError(f"Incomplete strategy triplet: {q}")
        hits = "".join(a for a in ARMS if q[1] in silver[q[0], a])
        result.append({**meta, "strategies": outcomes, "official_successes": hits,
                       "silver": hits[:1] or ("B" if q[0] in SINGLE else "C")})
    return result


def protected_metadata(upstream, musique, two_wiki):
    split_hashes = read_json(SPLITS / "audit.json")["locked_split_sha256"]
    blocks = {}
    for split, expected in split_hashes.items():
        path = SPLITS / f"{split}.jsonl"
        if sha256(path) != expected:
            raise ValueError(f"Modified Phase 3 split: {split}")
        blocks[split] = [{f: r[f] for f in ("dataset", "question_id", "question")} for r in read_lines(path)]
    blocks["historical_official"] = list(official_roster(upstream, "test"))
    blocks["prompt"] = [{"dataset": d, "question_id": qid} for d in DATASETS for qid in prompt_set_one(upstream, d)]
    blocks["earlier_smoke"] = [{"dataset": "musique", "question_id": qid}
                               for qid in sorted(set(read_json(ROOT / "results/phase2/smoke_test_run.json")["selected_qids"])
                               | set(read_json(ROOT / "results/phase3/argmax/classification/run.json")["end_to_end_qa_roster"]))]
    live = read_json(LIVE)
    mps = read_json(MPS)
    assets = {"musique_raw_dev": musique, "2wiki_raw_dev": two_wiki}
    for source, path in assets.items():
        if sha256(path) != live["source_sha256"][source]:
            raise ValueError(f"Unexpected roster source: {source}")
    if sha256(musique) != mps["source_sha256"]:
        raise ValueError("MuSiQue source differs from the sealed MPS roster.")
    raw = {"musique_raw_dev": {r["question_id"]: r["question_text"] for r in read_lines(musique)},
           "2wiki_raw_dev": {r["question_id"]: r["question_text"] for r in raw_two_wiki(two_wiki)},
           "released_test": {key(r): r["question"] for r in blocks["historical_official"]}}
    blocks["live"] = []
    for r in live["questions"]:
        source = raw[r["source"]]
        question = source[key(r) if r["source"] == "released_test" else r["question_id"]]
        if hashlib.sha256(question.encode()).hexdigest() != r["question_sha256"]:
            raise ValueError(f"Locked Live question changed: {key(r)}")
        blocks["live"].append({**r, "question": question})
    for split in ("development", "test"):
        blocks[f"mps_{split}"] = [{"dataset": "musique", "question_id": r["question_id"],
                                  "question": raw["musique_raw_dev"][r["question_id"]]}
                                 for r in mps[split]]
    return blocks, split_hashes


def overlaps(dev, blocks):
    """Record original reasons and Phase 5.5 barriers with the same reviewed cosine cutoff."""
    labels = defaultdict(dict)
    dev_keys = {key(r) for r in dev}
    by_block = {name: {key(r) for r in rows} for name, rows in blocks.items()}
    for name, rows in blocks.items():
        ids = {r["question_id"] for r in rows}
        texts = {normalized(r["question"]) for r in rows if "question" in r}
        for r in dev:
            reasons = []
            if r["question_id"] in ids:
                reasons.append("id")
            if normalized(r["question"]) in texts:
                reasons.append("normalized_text")
            if reasons:
                labels[key(r)][name] = reasons
    metadata = {key(r): r for r in dev}
    for rows in blocks.values():
        for r in rows:
            if "question" in r:
                metadata.setdefault(key(r), r)
    reviews = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"]
               for r in read_json(ROOT / "configs/near_duplicate_review.json")}
    near = {tuple(sorted((tuple(pair["a"]), tuple(pair["b"]))))
            for pair in candidate_pairs(list(metadata.values()), .95)}
    near = {p for p in near if reviews.get(p, True)}
    near |= {p for p, same in reviews.items() if same and all(k in metadata for k in p)}
    for edge in sorted(near):
        for a, b in (edge, edge[::-1]):
            if a in dev_keys:
                for name, keys in by_block.items():
                    if b in keys and "near" not in labels[a].get(name, ()):
                        labels[a].setdefault(name, []).append("near")
    return labels, near


def grouping(rows, near):
    roots = {key(r): key(r) for r in rows}

    def root(k):
        while k != roots[k]:
            k = roots[k]
        return k

    def join(a, b):
        a, b = sorted((root(a), root(b)))
        roots[b] = a

    for v in (lambda r: r["question_id"], lambda r: normalized(r["question"])):
        seen = {}
        for r in rows:
            join(key(r), seen.setdefault(v(r), key(r)))
    for a, b in near:
        if a in roots and b in roots:
            join(a, b)
    return ["/".join(root(key(r))) for r in rows]


def cohort(rows, protected, labels, phase45):
    previous = read_json(phase45 / "split_audit.json")
    deleted = {(d, qid) for split, d, qid in previous["dev_excluded_keys"] if split == DEVELOPMENT}
    original_blocks = ("train", "validation", "calibration", "test", "historical_official", "prompt")
    forbidden = frozenset(protected) - {"train"}
    partitions = {name: [] for name in ("original", "phase5_retained", "phase5_excluded", "classifier_train",
                                          "classifier_validation_calibration", "protected_test_evaluation",
                                          "independent_available", "admitted_train", "revised")}
    for r in rows:
        q = key(r)
        reasons = labels[q]
        if (q in deleted) != bool(set(original_blocks).intersection(reasons)):
            raise ValueError(f"Could not reproduce the Phase 5 disposition for {q}.")
        partitions["original"].append(r)
        partitions["phase5_excluded" if q in deleted else "phase5_retained"].append(r)
        if "train" in reasons:
            partitions["classifier_train"].append(r)
        if {"validation", "calibration"}.intersection(reasons):
            partitions["classifier_validation_calibration"].append(r)
        if {"test", "historical_official", "live", "mps_test", "earlier_smoke", "prompt"}.intersection(reasons):
            partitions["protected_test_evaluation"].append(r)
        if forbidden.intersection(reasons):
            continue
        if not reasons:
            r["fit_origin"] = "classifier_independent"
            partitions["independent_available"].append(r)
        elif (("id" in reasons["train"] or "normalized_text" in reasons["train"]) and q in deleted):
            r["fit_origin"] = "classifier_train_reuse_in_sample"
            partitions["admitted_train"].append(r)
        else:
            continue
        partitions["revised"].append(r)
    return partitions


def route_inputs(dev, source, origin, temperature):
    captured = index(read_lines(source), key)
    selected = {key(r) for r in dev}
    if selected != captured.keys():
        raise ValueError("Posterior cache does not cover the expected roster.")
    for r in dev:
        route = captured[key(r)]
        raw = probabilities(route["probabilities"])
        if (not np.allclose(raw, calibrated(route["raw_logits"], 1), atol=2e-6, rtol=0)
                or route["argmax"] != ARMS[int(np.argmax(raw))]):
            raise ValueError(f"Invalid LoRA posterior: {key(r)}")
        r.update(raw=raw, calibrated=calibrated(route["raw_logits"], temperature), posterior_origin=origin)


def partition_stats(rows):
    by_dataset = {d: [r for r in rows if r["dataset"] == d] for d in DATASETS}
    return {"all": stats(rows), "by_dataset": {d: stats(items) for d, items in by_dataset.items()}}


def stats(rows):
    n = len(rows)
    valid = [r for r in rows if "raw" in r]
    result = {"n": n, "observed_priority": dict(Counter(r["official_successes"][:1] or "none" for r in rows)),
              "official_success_pattern": dict(Counter(r["official_successes"] or "none" for r in rows)),
              "fit_labels_with_fallback": dict(Counter(r["silver"] for r in rows)), "posterior_n": len(valid),
              "posterior_source_counts": dict(Counter(r["posterior_origin"] for r in valid))}
    if valid:
        raw = np.array([r["raw"] for r in valid])
        result["posterior"] = {"mean": raw.mean(axis=0).tolist(),
                               "p10_median_p90": np.quantile(raw, [.1, .5, .9], axis=0).tolist(),
                               "argmax_counts": np.bincount(raw.argmax(axis=1), minlength=3).tolist()}
    if n:
        em = np.array([[r["strategies"][a]["exact_match"] for a in ARMS] for r in rows])
        f1 = np.array([[r["strategies"][a]["f1"] for a in ARMS] for r in rows])
        upper = f1.max(axis=1)
        result.update(all_em_zero_count=int((em.max(axis=1) == 0).sum()), all_em_zero_rate=float((em.max(axis=1) == 0).mean()),
                      all_f1_zero_count=int((upper == 0).sum()), all_f1_zero_rate=float((upper == 0).mean()), strategy_em=em.mean(axis=0).tolist(),
                      strategy_f1=f1.mean(axis=0).tolist(), oracle_f1=float(upper.mean()),
                      mean_regret=(upper[:, None] - f1).mean(axis=0).tolist())
    return result
