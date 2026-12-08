import csv
from collections import defaultdict
from statistics import fmean

from .io import index

METRICS = ("exact_match", "f1", "accuracy", "retrieval_steps", "relative_time")
ROW_METRICS = (*METRICS[:-1], "precision", "recall")


def case_key(row):
    return row["llm"], row["dataset"], row["split"], row["question_id"]


def adaptive_rows(rows, routes):
    selected = index(routes, case_key)
    for key, row in selected.items():
        if row["classifier_prediction"] not in {"A", "B", "C"}:
            raise ValueError(f"Invalid classifier strategy for {key}")
    matched = set()
    output = []
    for row in rows:
        key = case_key(row)
        route = selected.get(key)
        if route and row["strategy"] == route["classifier_prediction"]:
            output.append({**row, "strategy": "adaptive", "classifier_prediction": row["strategy"]})
            matched.add(key)
    if selected.keys() - matched:
        raise ValueError(f"{len(selected.keys() - matched)} classifier routes could not be joined to a strategy row")
    return output


def paper_values(path):
    with path.open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            values = row["em_f1_acc_step_time_in_dataset_order"].split()
            datasets = row["datasets"].split()
            if len(values) != len(datasets) * len(METRICS):
                raise ValueError(f"Malformed paper row: {row}")
            for position, dataset in enumerate(datasets):
                start = position * len(METRICS)
                for metric, value in zip(METRICS, values[start:start + len(METRICS)], strict=True):
                    yield row["model"], dataset, row["strategy"], metric, float(value), row["table"]


def aggregate(rows, audit, adaptive_kind):
    groups = defaultdict(list)
    for row in rows:
        groups[row["llm"], row["dataset"], row["split"], row["strategy"]].append(row)
    runs = {(run["model"], run["dataset"], run["split"], run["strategy"]): run for run in audit["runs"]}
    coverage = {(row["model"], row["dataset"], row["split"]): row["questions"] for row in audit["coverage"]}
    result = {}
    for key, group in sorted(groups.items()):
        expected = coverage[key[:3]]
        run = runs.get(key, {})
        elapsed = run.get("archive_run_seconds")
        single_run = runs.get((*key[:3], "B"), {})
        baseline_elapsed = single_run.get("archive_run_seconds")
        archive_n = run.get("archive_prediction_count")
        single_n = single_run.get("archive_prediction_count")
        mean_seconds = elapsed / archive_n if elapsed is not None and archive_n else None
        baseline_seconds = baseline_elapsed / single_n if baseline_elapsed is not None and single_n else None
        result[key] = {
            "model": key[0], "dataset": key[1], "split": key[2], "strategy": key[3], "expected": expected,
            "scored": sum(row["status"] == "valid" for row in group),
            "metric_profile": "+".join(sorted({row["metric_profile"] for row in group})),
            "archive_run_seconds": elapsed, "archive_mean_seconds": mean_seconds,
            "relative_time": mean_seconds / baseline_seconds if mean_seconds is not None and baseline_seconds else None,
            "adaptive_kind": adaptive_kind if key[3] == "adaptive" else "",
        }
        for metric in ROW_METRICS:
            values = [row.get(metric) for row in group if row.get(metric) is not None]
            result[key][metric] = fmean(values) if values else None
            result[key][f"{metric}_n"] = len(values)
    return result


def compare(published, aggregates, split):
    output = []
    for model, dataset, strategy, metric, paper, table in published:
        if dataset == "macro":
            cells = [row for key, row in aggregates.items() if key[0] == model and key[2:] == (split, strategy)]
        else:
            cell = aggregates.get((model, dataset, split, strategy))
            cells = [cell] if cell else []
        explanation = ""
        required = 6 if dataset == "macro" else 1
        replay = None
        if len(cells) != required:
            explanation = "Original classifier routes unavailable" if strategy == "adaptive" else "Missing run"
        elif strategy == "adaptive" and any(row["adaptive_kind"] != "historical" for row in cells):
            explanation = "User-supplied checkpoint routing is a separate experiment"
        elif any(row[metric] is None for row in cells):
            explanation = "Original relative time requires timing for the complete adaptive run"
        else:
            values = []
            for row in cells:
                value = row[metric]
                if metric in ("exact_match", "f1", "accuracy"):
                    digits = 3 if row["dataset"] == "musique" or (
                        metric != "accuracy" and row["dataset"] in {"squad", "nq", "trivia"}
                    ) else 5
                    value = round(value, digits) * 100
                values.append(value)
            replay = fmean(values)
            if any(row["scored"] != row["expected"] or
                   (metric in ROW_METRICS and row[f"{metric}_n"] != row["expected"]) for row in cells):
                explanation = "Incomplete aligned denominator"
            elif metric == "relative_time":
                explanation = "Ratio of archived whole-run seconds to the matched single-step run"
            elif metric in ("exact_match", "f1", "accuracy") and any(
                "released_spans_only" in row["metric_profile"] for row in cells
            ):
                explanation = "Released spans only; original evaluation includes raw answer aliases"
            elif abs(replay - paper) > 0.005000001:
                explanation = "Release score differs from the published value; see reproduction report"
                if (model, dataset, strategy, metric) == ("flan_t5_xl", "2wikimultihopqa", "B", "f1"):
                    explanation = "Archived evaluator rounds F1 to three decimals before conversion to percent"
            elif metric in ("exact_match", "f1", "accuracy") and any(
                "released_context_aliases" in row["metric_profile"] for row in cells
            ):
                explanation = "MuSiQue aliases reconstructed from pinned alias map and released contexts"
        output.append({
            "model": model, "dataset": dataset, "split": split, "strategy": strategy, "metric": metric,
            "paper_table": table, "paper_value": paper, "reproduced_value": round(replay, 8) if replay is not None else None,
            "absolute_difference": round(abs(replay - paper), 8) if replay is not None else None,
            "matches_paper_precision": abs(replay - paper) <= 0.005000001 if replay is not None else None,
            "explanation": explanation,
        })
    return output
