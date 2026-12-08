"""Question metadata, grouping and outcome-only cache access."""
import hashlib
import unicodedata
from collections import Counter, defaultdict

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import StratifiedGroupKFold

from .io import read_lines

ARMS = "ABC"
METRICS = ("exact_match", "f1", "accuracy", "retrieval_steps")


def normalized(text):
    return " ".join("".join(
        " " if unicodedata.category(char).startswith("P") else char
        for char in unicodedata.normalize("NFKC", text).casefold()
    ).split())


def key(row):
    return row["dataset"], row["question_id"]


def metadata(cache):
    records = {}
    for row in read_lines(cache):
        item = {field: row[field] for field in ("dataset", "question_id", "question", "split")}
        previous = records.setdefault(key(item), item)
        if previous != item:
            raise ValueError(f"Inconsistent source question {key(item)}")
    return [records[k] for k in sorted(records)]


def candidate_pairs(items, threshold):
    text = [normalized(row["question"]) for row in items]
    # Unweighted character n-gram cosine for overlap detection only, never an estimator input.
    vectorizer = TfidfVectorizer(analyzer="char", ngram_range=(3, 5), use_idf=False, binary=True)
    matrix = vectorizer.fit_transform(text)
    candidates = []
    for start in range(0, len(text), 256):
        product = (matrix[start:start + 256] @ matrix.T).tocoo()
        for i, j, score in zip(product.row + start, product.col, product.data, strict=True):
            if i < j and score >= threshold and text[i] != text[j]:
                candidates.append({"a": list(key(items[i])), "b": list(key(items[j])),
                                   "cosine": round(float(score), 6), "a_text": items[i]["question"],
                                   "b_text": items[j]["question"]})
    return sorted(candidates, key=lambda row: (row["a"], row["b"]))


def locked_split(items, reviewed, config, stage):
    parents = {key(row): key(row) for row in items}

    def root(k):
        while k != parents[k]:
            parents[k] = parents[parents[k]]
            k = parents[k]
        return k

    def union(a, b):
        a, b = sorted((root(a), root(b)))
        parents[b] = a

    for prop in (lambda row: row["question_id"], lambda row: normalized(row["question"])):
        seen = {}
        for row in items:
            union(key(row), seen.setdefault(prop(row), key(row)))
    for review in reviewed:
        if review["same_question"]:
            union(tuple(review["a"]), tuple(review["b"]))
    groups = defaultdict(list)
    for row in items:
        group = root(key(row))
        group_id = hashlib.sha256(repr(group).encode()).hexdigest()[:20]
        groups[group_id].append({**row, "group": group_id})
    dev, test, dropped = [], [], []
    for group in groups.values():
        mixed = any(row["split"] == "test" for row in group)
        for row in group:
            if row["split"] == "test":
                test.append({**row, "assigned": "test"})
            elif mixed:
                dropped.append({**row, "assigned": "excluded_dev_overlap"})
            else:
                dev.append(row)
    dev.sort(key=key)
    test.sort(key=key)
    if stage != "full":
        limits = {"smoke": 24, "pilot": 100}
        keep = defaultdict(set)
        for row in dev:
            if len(keep[row["dataset"]]) < limits[stage]:
                keep[row["dataset"]].add(row["group"])
        chosen = set().union(*keep.values())
        dev = [row for row in dev if row["group"] in chosen]
    y = [row["dataset"] for row in dev]
    group_names = [row["group"] for row in dev]
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=config["seed"])
    _, validation = next(folds.split(np.zeros(len(dev)), y, group_names))
    validation = set(validation)
    return [dict(row, assigned="validation" if i in validation else "train")
            for i, row in enumerate(dev)] + (test if stage == "full" else []) + dropped


def load_outcomes(cache, roster, models):
    pools = {model: {} for model in models}
    questions = {key(row): row for row in roster}
    for row in read_lines(cache):
        query_key = key(row)
        if row["llm"] not in pools or query_key not in questions or questions[query_key]["split"] != row["split"]:
            continue
        k = query_key + (row["strategy"],)
        pool = pools[row["llm"]]
        if k in pool or row["status"] != "valid" or any(row[field] is None for field in METRICS):
            raise ValueError(f"Invalid or duplicate replay row {row['llm']} {k}")
        pool[k] = row
    return pools


def arrays(pool, roster):
    records = [[pool[key(row) + (arm,)] for arm in ARMS] for row in roster]
    return {field: np.array([[item[field] for item in group] for group in records])
            for field in METRICS}


def audit_counts(items):
    return dict(Counter(f"{row['assigned']}/{row['dataset']}" for row in items))
