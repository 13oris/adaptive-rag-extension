"""Read the released answers, locked LoRA posteriors and cohort provenance."""
from collections import Counter, defaultdict
import json
import math
import tarfile

import numpy as np

from _common import ROOT
from _phase2 import prompt_set_one, sha256
from _phase3 import DATASETS
from adaptive_rag_extension.cost_router import ARMS, calibrated, probabilities
from adaptive_rag_extension.io import index, read_json, read_lines
from adaptive_rag_extension.metrics import SINGLE, score
from adaptive_rag_extension.study_data import candidate_pairs, key, normalized
from colab_rosters import HISTORICAL, PHASE4, protected

DEVELOPMENT = "dev_500"
PHASE45 = ROOT / ".cache-local-m3/phase45/offline-mps"
CALIBRATION = ROOT / "results/phase3_5/calibration_metrics.json"
PROFILES = {"official_answer", "released_spans_only", "released_context_aliases"}
SOURCE_ARMS = ("nor_qa", "oner_qa", "ircot_qa")


def overlap(rows, reference):
    ids = {r["question_id"] for r in reference}
    texts = {normalized(r["question"]) for r in reference}
    return {"id": sum(r["question_id"] in ids for r in rows),
            "normalized_question": sum(normalized(r["question"]) in texts for r in rows),
            "either": sum(r["question_id"] in ids or normalized(r["question"]) in texts for r in rows)}


def original_labels(upstream, split):
    suffix = "dev_500_subsampled" if split == DEVELOPMENT else "test_subsampled"
    maps = {}
    with tarfile.open(upstream / "predictions.tar.gz", "r:gz") as archive:
        for member in archive:
            path = member.name
            if (f"/{split}/" not in path or "/zero_single_multi_classification__" not in path
                    or "_flan_t5_xl_" not in path):
                continue
            folder, name = path.split("/")[-2:]
            dataset = name.split("__")[1].split("_to_")[0]
            arm = ARMS[next(i for i, prefix in enumerate(SOURCE_ARMS) if folder.startswith(prefix + "_"))]
            expected = f"{SOURCE_ARMS[ARMS.index(arm)]}_flan_t5_xl_{dataset}____prompt_set_1"
            if arm != "A":
                expected += f"___bm25_retrieval_count__{15 if arm == 'B' else 6}___distractor_count__1"
            if folder != expected or name != f"zero_single_multi_classification__{dataset}_to_{dataset}__{suffix}.json":
                continue
            if (dataset, arm) in maps:
                raise ValueError(f"Duplicate published silver source: {dataset}/{arm}")
            maps[dataset, arm] = set(json.load(archive.extractfile(member)))
    if set(maps) != {(d, a) for d in DATASETS for a in ARMS}:
        raise ValueError(f"Incomplete silver source for {split}.")
    return maps


def official_roster(upstream, split):
    suffix = "dev_500_subsampled" if split == DEVELOPMENT else "test_subsampled"
    with tarfile.open(upstream / "processed_data.tar.gz", "r:gz") as archive:
        members = {m.name.removeprefix("./"): m for m in archive if m.isfile()}
        for d in DATASETS:
            with archive.extractfile(members[f"processed_data/{d}/{suffix}.jsonl"]) as stream:
                for line in stream:
                    r = json.loads(line)
                    yield {"dataset": d, "question_id": r["question_id"], "question": r["question_text"]}


def classifier_identity(split, parent=PHASE45):
    path = parent / "routes" / split / "protocol.json"
    return read_json(path)["adapter"]


def validate_cohort(path, upstream, split, temperature):
    official = index(official_roster(upstream, split), key)
    silver = original_labels(upstream, split)
    classifier_rows = index(read_lines(path.parent / "routes" / split / "classifier_probabilities.jsonl"), key)
    rows = sorted(index(read_lines(path), key).values(), key=key)
    ranges = Counter()
    for r in rows:
        d, qid = key(r)
        c, outcomes = r["classifier"], r["strategies"]
        expected_observation = "official_development_fit" if split == DEVELOPMENT else HISTORICAL
        if (r["split"] != split or r["observation"] != expected_observation or r["question"] != official[key(r)]["question"]
                or not isinstance(qid, str) or not qid or not all(isinstance(g, str) for g in r["gold_answers"])
                or not r["gold_answers"] or set(outcomes) != set(ARMS) or c != classifier_rows[key(r)]
                or c["device"] != "mps" or c["cpu_fallback"] != "disabled"):
            raise ValueError(f"Invalid cohort record: {key(r)}")
        raw = probabilities(c["probabilities"])
        logits = c["raw_logits"]
        if (not np.allclose(raw, calibrated(logits, 1), atol=2e-6, rtol=0)
                or c["argmax"] != ARMS[int(np.argmax(raw))]):
            raise ValueError(f"Invalid frozen route: {key(r)}")
        r["raw"] = raw
        r["calibrated"] = calibrated(logits, temperature)
        for a, item in outcomes.items():
            predicted = item["predicted_answer"]
            step = item["retrieval_steps"]
            if (not isinstance(predicted, (list, str)) or item["metric_profile"] not in PROFILES
                    or type(step) is not int or step < 0 or (a != "C" and step != ARMS.index(a))
                    or (a == "C" and step < 1)):
                raise ValueError(f"Invalid cached strategy: {key(r)}/{a}")
            rescored = score(predicted, r["gold_answers"], d, upstream)
            for metric in ("exact_match", "f1"):
                if not 0 <= item[metric] <= 1 or not math.isclose(item[metric], rescored[metric], abs_tol=1e-12):
                    raise ValueError(f"Official metric mismatch: {key(r)}/{a}/{metric}")
            item["accuracy"] = rescored["accuracy"]
            ranges[d, item["metric_profile"]] += 1
        correct = [a for a in ARMS if qid in silver[d, a]]
        r["silver_source"] = "official_normalized_match" if correct else "dataset_binary_fallback"
        # Official silver omits all-wrong questions. Use the upstream binary inductive bias.
        r["silver"] = correct[0] if correct else ("B" if d in SINGLE else "C")
        r["replay_em_priority"] = next((a for a in ARMS if outcomes[a]["exact_match"]), None)
        r["official_silver_priority"] = next(iter(correct), None)
    expected = 1707 if split == DEVELOPMENT else 3000
    if len(rows) != expected or set(DATASETS) != {r["dataset"] for r in rows} or set(classifier_rows) != {key(r) for r in rows}:
        raise ValueError(f"{split}: expected {expected} aligned rows.")
    return rows, {"rows": len(rows), "sha256": sha256(path),
                  "metric_profiles_strategy_rows": [{"dataset": d, "profile": p, "n": n} for (d, p), n in sorted(ranges.items())],
                  "official_silver_vs_replay_em_priority_mismatch": sum(r["replay_em_priority"] != r["official_silver_priority"] for r in rows)}


def dev_groups_and_audit(rows, upstream, phase45):
    protected_rows, hashes = protected()
    previous = read_json(phase45 / "split_audit.json")
    historical_meta = list(official_roster(upstream, "test"))
    dev_keys = {key(r) for r in rows}
    excluded = {(d, qid) for split, d, qid in previous["dev_excluded_keys"] if split == DEVELOPMENT}
    full_dev = set(map(key, official_roster(upstream, DEVELOPMENT)))
    if (hashes != previous["protected_splits"] or full_dev - dev_keys != excluded
            or len(excluded) != previous["dev_excluded_count"]):
        raise ValueError("Phase 4.5 lineage does not match the locked posteriors.")
    prompt_ids = {v for d in DATASETS for v in prompt_set_one(upstream, d)}
    checks = {
        "classifier": overlap(rows, protected_rows),
        "historical": overlap(rows, historical_meta),
        "prompt_ids": sum(r["question_id"] in prompt_ids for r in rows),
    }
    if checks["classifier"]["either"] or checks["historical"]["either"] or checks["prompt_ids"]:
        raise ValueError(f"Protected cohort overlaps Development: {checks}")

    reviews = {tuple(sorted((tuple(r["a"]), tuple(r["b"])))): r["same_question"]
               for r in read_json(ROOT / "configs/near_duplicate_review.json")}
    metadata = list({key(r): r for r in protected_rows + historical_meta + rows}.values())
    edges = {tuple(sorted((tuple(pair["a"]), tuple(pair["b"]))))
             for pair in candidate_pairs(metadata, .95)}
    edges = {p for p in edges if reviews.get(p, True)}
    edges |= {p for p, same in reviews.items() if same}
    barrier = {key(r) for r in protected_rows + historical_meta}
    crossings = [p for p in edges if dev_keys.intersection(p) and barrier.intersection(p)]
    if crossings:
        raise ValueError(f"Near-duplicate protected overlap: {crossings[:5]}")

    def root(k):
        while parents[k] != k:
            k = parents[k]
        return k

    def join(a, b):
        a, b = sorted((root(a), root(b)))
        parents[b] = a

    parents = {key(r): key(r) for r in rows}
    for field in (lambda r: r["question_id"], lambda r: normalized(r["question"])):
        seen = {}
        for r in rows:
            join(key(r), seen.setdefault(field(r), key(r)))
    for a, b in edges:
        if a in parents and b in parents:
            join(a, b)
    groups = ["/".join(root(key(r))) for r in rows]
    counts = Counter((r["dataset"], r["silver"]) for r in rows)
    all_wrong = Counter(r["dataset"] for r in rows if r["silver_source"] == "dataset_binary_fallback")
    zero_f1 = Counter(r["dataset"] for r in rows if max(v["f1"] for v in r["strategies"].values()) == 0)
    silver = original_labels(upstream, DEVELOPMENT)
    orig = list(official_roster(upstream, DEVELOPMENT))
    with_published_match = [r for r in orig if any(r["question_id"] in silver[r["dataset"], a] for a in ARMS)]
    return groups, {**checks, "near_duplicate_threshold": .95, "near_duplicate_crossings": len(crossings),
                    "phase45_excluded": len(excluded), "protected_split_sha256": hashes,
                    "dev_groups": len(set(groups)), "dev_duplicate_group_members": len(groups) - len(set(groups)),
                    "class_distribution": {d: {a: counts[d, a] for a in ARMS} for d in DATASETS},
                    "official_all_wrong_binary_fallback": dict(all_wrong), "all_f1_zero": dict(zero_f1),
                    "original_dev_with_any_published_exact_match": len(with_published_match),
                    "matched_original_dev_excluded": sum(key(r) in excluded for r in with_published_match),
                    "matched_original_dev_overlap_with_classifier": overlap(with_published_match, protected_rows)}


def mps_costs():
    rows = list(read_lines(PHASE4 / "dev_strategy_results.jsonl"))
    locked = {r["question_id"] for r in read_json(PHASE4 / "split_manifest.json")["development"]}
    paired = defaultdict(dict)
    for r in rows:
        if not r["phase4_mode"].startswith("fixed_"):
            continue
        arm = r["selected_strategy"]
        if (r["qid"] not in locked or arm in paired[r["qid"]] or r["status"] != "pass"
                or r["device"] != "mps:0" or r["phase4_mode"] != f"fixed_{arm}"):
            raise ValueError("Unexpected Phase 4 Development cost row.")
        paired[r["qid"]][arm] = r
    if set(paired) != locked or len(locked) != 30 or any(set(r) != set(ARMS) for r in paired.values()):
        raise ValueError("Expected 30 complete Phase 4 MPS triplets.")
    costs = {"mps_tokens": lambda r: r["input_tokens"] + r["output_tokens"],
             "mps_latency": lambda r: r["strategy_end_to_end_s"]}
    return {name: vector(np.array([[measure(q[a]) for a in ARMS] for q in paired.values()]))
            for name, measure in costs.items()}


def vector(values):
    values = np.asarray(values)
    means = values.mean(axis=0)
    if np.any(~np.isfinite(values)) or np.any(values < 0) or means[2] <= 0:
        raise ValueError("Invalid cost measurements.")
    return {"n": len(values), "mean": means.tolist(), "normalized": (means / means[2]).tolist(), "order": list(ARMS)}
