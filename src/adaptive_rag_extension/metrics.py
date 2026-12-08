import importlib.util
import re
import sys
from functools import lru_cache
from pathlib import Path

import ftfy

SINGLE = {"nq", "squad", "trivia"}


@lru_cache(maxsize=None)
def evaluators(upstream):
    sys.path.insert(0, str(upstream))
    paths = {
        "single": "metrics/squad_answer_em_f1.py",
        "hotpotqa": "official_evaluation/hotpotqa/hotpot_evaluate_v1.py",
        "2wikimultihopqa": "official_evaluation/2wikimultihopqa/2wikimultihop_evaluate_v1.1.py",
        "musique": "official_evaluation/musique/metrics/answer.py",
    }
    modules = {}
    try:
        for name, path in paths.items():
            spec = importlib.util.spec_from_file_location(f"adaptive_upstream_{name}", Path(upstream) / path)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules[name] = module
    finally:
        sys.path.remove(str(upstream))
    return modules


def official_prediction(raw, dataset):
    if dataset not in SINGLE:
        return " ".join(map(str, raw)) if isinstance(raw, list) else str(raw)
    if isinstance(raw, list):
        raw = str(raw[0]) if raw else ""
    elif raw.strip().startswith("[") or raw.strip().endswith("]"):
        raw = raw.replace('"', "").replace("[", "").replace("]", "").split(",")[0]
    if raw.startswith('"') and raw.endswith('"'):
        raw = raw[1:-1]
    chain = re.match(r".* answer is:? (.*)\.?", raw)
    return chain[1].removesuffix(".") if chain else raw


def score(raw, golds, dataset, upstream):
    prediction = official_prediction(raw, dataset)
    metric = evaluators(upstream)["single" if dataset in SINGLE else dataset]
    normalized = metric.normalize_answer(prediction)
    accuracy = max(int(metric.normalize_answer(gold) in normalized) for gold in golds)
    if dataset in SINGLE:
        prediction = ftfy.fix_text(prediction)
        golds = [ftfy.fix_text(answer) for answer in golds]
    if dataset in SINGLE or dataset == "musique":
        return {
            "exact_match": max(metric.compute_exact(gold, prediction) for gold in golds),
            "f1": max(metric.compute_f1(gold, prediction) for gold in golds),
            "accuracy": accuracy,
        }
    precision_recall = [metric.f1_score(prediction, gold) for gold in golds]
    return {
        "exact_match": int(any(metric.exact_match_score(prediction, gold) for gold in golds)),
        "f1": max(scores[0] for scores in precision_recall),
        "accuracy": accuracy,
        "precision": max(scores[1] for scores in precision_recall),
        "recall": max(scores[2] for scores in precision_recall),
    }
