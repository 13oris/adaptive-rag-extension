from collections import Counter

from .io import digest, index, read_json, read_lines
from .metrics import score


def official_runs(root, dataset, split, eval_stem, model, prefix):
    directory = root / "predictions" / split
    name = f"{prefix}_{model}_{dataset}____prompt_set_1"
    run_stem = f"{dataset}_to_{dataset}__{eval_stem}"
    filename = f"prediction__{run_stem}.json"
    paths = [
        folder / filename for folder in directory.glob(f"{name}*")
        if (folder.name == name or folder.name.startswith(name + "___"))
        and (folder / filename).is_file()
    ]
    if len(paths) > 1:
        raise ValueError(f"Ambiguous released configuration: {paths}")
    return paths[0] if paths else None


def chain_steps(path, ids):
    steps = {}
    for block in path.read_text(encoding="utf-8").split("\n\n"):
        block = block.strip()
        if not block:
            continue
        qid = block.splitlines()[0].strip()
        if qid not in ids or qid in steps:
            raise ValueError(f"{path}: unknown or duplicate chain ID {qid}")
        steps[qid] = 1 + sum("Exit? No." in line for line in block.splitlines())
    return steps


def compare_ids(left, right):
    return {"missing": sorted(left.keys() - right.keys()), "extra": sorted(right.keys() - left.keys())}


def leak_counts(train, test, key):
    return len({key(row) for row in train} & {key(row) for row in test})


def leak_audit(root, corpora, datasets, models):
    audit = {}
    classifier = root / "classifier" / "data" / "musique_hotpot_wiki2_nq_tqa_sqd"
    eval_rows = [
        {"dataset_name": dataset, "id": qid, "question": row["question_text"]}
        for dataset in datasets for qid, row in corpora[dataset, "test"].items()
    ]

    def by_id(row):
        return row["dataset_name"], row["id"]

    def by_text(row):
        return row["dataset_name"], " ".join(row["question"].casefold().split())

    for model in models:
        path = classifier / model / "binary_silver" / "train.json"
        if not path.exists():
            audit[model] = None
            continue
        train = read_json(path)
        valid = read_json(classifier / model / "silver" / "valid.json")
        audit[model] = {
            "train_rows": len(train), "train_duplicate_ids": len(train) - len({by_id(row) for row in train}),
            "train_test_shared_ids": leak_counts(train, eval_rows, by_id),
            "train_test_shared_normalized_questions": leak_counts(train, eval_rows, by_text),
            "silver_validation_rows": len(valid),
            "silver_validation_test_shared_ids": leak_counts(valid, eval_rows, by_id),
            "train_label_counts": dict(Counter(row["answer"] for row in train)),
        }
    return audit


def musique_aliases(question, aliases):
    # Mirrors the pinned MuSiQue converter's end-question and in-context rules.
    end_id = str(int(question["question_id"].split("_")[-1]))
    context = "  ".join(
        paragraph["title"] + " " + paragraph["paragraph_text"] for paragraph in question["contexts"]
    ).lower()
    return sorted({
        *question["answers_objects"][0]["spans"],
        *(answer for answer in aliases.get(end_id, []) if answer.lower().strip() in context),
    })


def build(root, upstream, config_root, raw_gold=None):
    settings = read_json(config_root / "datasets.json")
    models = read_json(config_root / "models.json")
    strategies = read_json(config_root / "baseline.json")
    corpora = {}
    data_issues = []
    for dataset in settings["datasets"]:
        for split, stem in settings["splits"].items():
            file = root / "processed_data" / dataset / f"{stem}.jsonl"
            questions = index(read_lines(file), lambda row: row["question_id"])
            for qid, row in questions.items():
                if not isinstance(qid, str) or not qid or row.get("dataset", dataset) != dataset:
                    raise ValueError(f"{file}: malformed or inconsistent question ID {qid}")
            corpora[dataset, split] = questions
            if len(questions) != settings["expected_questions_per_dataset_split"]:
                data_issues.append({"path": str(file.relative_to(root)), "unexpected_question_count": len(questions)})
        dev, test = corpora[dataset, "dev_500"], corpora[dataset, "test"]
        id_overlap = sorted(dev.keys() & test.keys())
        text_overlap = leak_counts(dev.values(), test.values(), lambda row: " ".join(row["question_text"].casefold().split()))
        if id_overlap or text_overlap:
            data_issues.append({"dataset": dataset, "dev_test_shared_ids": id_overlap,
                                "dev_test_shared_normalized_questions": text_overlap})

    supplemental = {}
    if raw_gold:
        for dataset in ("2wikimultihopqa", "musique", "hotpotqa"):
            file = raw_gold / f"{dataset}.json"
            if file.is_file():
                supplemental[dataset] = read_json(file)

    musique_map = read_json(upstream / "official_evaluation/musique/.answer_aliases.json")
    rows = []
    runs = []
    coverage = []
    for (dataset, split), questions in corpora.items():
        stem = settings["splits"][split]
        for model in models:
            counts = Counter()
            for strategy in "ABC":
                path = official_runs(root, dataset, split, stem, model, strategies[strategy])
                predictions = read_json(path) if path else {}
                run = {
                    "model": model, "dataset": dataset, "split": split, "strategy": strategy,
                    "expected": len(questions), "source_file": path.relative_to(root).as_posix() if path else None,
                    "id_alignment": compare_ids(questions, predictions),
                }
                gold = {}
                steps = {}
                archived = None
                duration = None
                if path:
                    suffix = path.name.removeprefix("prediction__")
                    gold = read_json(path.with_name(f"ground_truth__{suffix}"))
                    config = path.with_name(f"config__{suffix.removesuffix('.json')}.jsonnet")
                    config_text = config.read_text(encoding="utf-8")
                    run["source_configuration"] = config.relative_to(root).as_posix()
                    run["source_configuration_sha256"] = digest(config)
                    model_id = models[model]["identifier"]
                    if f'"{model_id}"' not in config_text and f'"{model_id.removeprefix("google/")}"' not in config_text:
                        raise ValueError(f"Model {model_id} absent from {config}")
                    chain_file = path.with_name(f"{path.stem}_chains.txt")
                    if strategy == "C" and chain_file.is_file():
                        steps = chain_steps(chain_file, predictions)
                    steps_file = path.with_name("stepNum.json")
                    if strategy == "C" and steps_file.is_file():
                        published_steps = read_json(steps_file)
                        run["archived_step_disagreements"] = sum(
                            steps.get(qid) != published_steps.get(qid) for qid in steps.keys() | published_steps.keys()
                        )
                    metric_file = path.with_name(f"official_evaluation_metrics__{suffix}")
                    archived = read_json(metric_file) if metric_file.is_file() else None
                    duration_file = path.with_name(f"{path.stem}_time_taken.txt")
                    if duration_file.is_file():
                        duration = int(duration_file.read_text())
                run["archive_prediction_count"] = len(predictions)
                run["archive_run_seconds"] = duration
                run["archive_official_qa_metrics"] = archived
                run["gold_alignment"] = compare_ids(questions, gold)
                run["gold_mismatches"] = []
                run["missing_steps"] = []
                run["unexpected_prediction_ids"] = run["id_alignment"]["extra"]
                run["unexpected_prediction_count"] = len(run["unexpected_prediction_ids"])
                for qid, question in sorted(questions.items()):
                    primary = question["answers_objects"][0]["spans"]
                    if not primary or not all(isinstance(answer, str) for answer in primary):
                        raise ValueError(f"{dataset}/{split}/{qid}: invalid ground-truth spans")
                    agrees = qid in gold and set(gold[qid]) == set(primary)
                    if qid in gold and not agrees:
                        run["gold_mismatches"].append(qid)
                    raw = predictions.get(qid)
                    if raw is not None and not isinstance(raw, (list, str)):
                        raise ValueError(f"{dataset}/{split}/{qid}: invalid prediction")
                    step = {"A": 0, "B": 1, "C": steps.get(qid)}[strategy] if raw is not None else None
                    if raw is not None and step is None:
                        run["missing_steps"].append(qid)
                    references = supplemental.get(dataset, {}).get(qid) if split == "test" else None
                    if references is not None and not set(primary).intersection(references):
                        raise ValueError(f"{dataset}/{qid}: raw and processed gold mismatch")
                    if references is not None:
                        profile = "official_answer"
                    elif dataset == "musique" and split == "test":
                        references = musique_aliases(question, musique_map)
                        profile = "released_context_aliases"
                    elif dataset == "2wikimultihopqa" or dataset == "musique":
                        profile = "released_spans_only"
                    else:
                        profile = "official_answer"
                    references = references or primary
                    valid = raw is not None and agrees
                    values = score(raw, references, dataset, upstream) if valid else {}
                    if any(not 0 <= value <= 1 for value in values.values()):
                        raise ValueError(f"{dataset}/{qid}: invalid scores {values}")
                    counts[qid] += valid
                    rows.append({
                        "question_id": qid, "dataset": dataset, "split": split,
                        "question": question["question_text"], "ground_truth_answers": references,
                        "released_gold_spans": primary, "llm": model, "strategy": strategy,
                        "predicted_answer": raw, "f1": values.get("f1"), "exact_match": values.get("exact_match"),
                        "accuracy": values.get("accuracy"), "precision": values.get("precision"),
                        "recall": values.get("recall"), "metric_profile": profile,
                        "retrieval_steps": step, "latency_seconds": None,
                        "input_tokens": None, "output_tokens": None, "classifier_prediction": None,
                        "classifier_probability_a": None, "classifier_probability_b": None,
                        "classifier_probability_c": None, "source_file": run["source_file"],
                        "source_record_id": qid if qid in predictions else None,
                        "status": "valid" if valid else "missing_prediction" if raw is None else "gold_unverified",
                    })
                run["aligned_scored_count"] = sum(row["status"] == "valid" for row in rows[-len(questions):]) if questions else 0
                runs.append(run)
            coverage.append({"model": model, "dataset": dataset, "split": split,
                             "questions": len(questions), "all_three_valid": sum(value == 3 for value in counts.values()),
                             "incomplete": len(questions) - sum(value == 3 for value in counts.values())})
    metadata_fields = ["retrieval_steps", "latency_seconds", "input_tokens", "output_tokens", "classifier_prediction",
                       "classifier_probability_a", "classifier_probability_b", "classifier_probability_c"]
    return rows, {
        "coverage": coverage, "runs": runs, "data_issues": data_issues,
        "null_counts": {field: sum(row[field] is None for row in rows) for field in metadata_fields},
        "classifier_leakage_audit": leak_audit(root, corpora, settings["datasets"], models),
    }
