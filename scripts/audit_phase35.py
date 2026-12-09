#!/usr/bin/env python3
"""Audit and calibrate the frozen Phase 3 classifier without selecting a new model."""
import argparse
from collections import Counter
import csv
import json
from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import log_softmax
from sklearn.metrics import auc, average_precision_score, balanced_accuracy_score, precision_recall_curve, roc_auc_score

from _local_m3 import flush_json, now
from _phase2 import read_jsonl, sha256, upstream_path
from _phase3 import DATASETS, LABELS, RESULTS, SPLITS
from _phase3_model import load_classifier
from adaptive_rag_extension.study_data import normalized
from phase3_classifier_inference import chosen_adapter, metrics, score_rows
from prepare_phase3_data import load_sources, prepare

PARTITIONS = ("train", "validation", "calibration", "test")
PHASE35 = RESULTS.parent / "phase3_5"


def table(path, rows):
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, rows[0].keys(), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def logits(rows):
    return np.array([[r[f"score_{c.lower()}"] for c in LABELS] for r in rows], dtype=np.float64)


def targets(rows):
    return np.array([LABELS.index(r["label"]) for r in rows])


def calibrate(scores, temperature):
    return np.exp(log_softmax(scores / temperature, axis=1))


def fit_temperature(rows):
    x, y = logits(rows), targets(rows)
    result = minimize_scalar(
        lambda log_t: -log_softmax(x / np.exp(log_t), axis=1)[np.arange(len(y)), y].mean(),
        bounds=(-5, 5), method="bounded", options={"xatol": 1e-10},
    )
    if not result.success:
        raise RuntimeError(result.message)
    return float(np.exp(result.x))


def with_probabilities(rows, probabilities):
    return [dict(row, **{f"p_{c.lower()}": float(p) for c, p in zip(LABELS, vector, strict=True)})
            for row, vector in zip(rows, probabilities, strict=True)]


def class_ece(p, y):
    bins = np.minimum((p * 15).astype(int), 14)
    trace = []
    for i in range(15):
        mask = bins == i
        n = int(mask.sum())
        trace.append({"count": n, "observed": float(y[mask].mean()) if n else None,
                      "probability": float(p[mask].mean()) if n else None})
    return {"ece": sum(t["count"] / len(y) * abs(t["observed"] - t["probability"])
                       for t in trace if t["count"]), "bins": trace}


def distribution(rows):
    p = np.array([[r[f"p_{c.lower()}"] for c in LABELS] for r in rows])
    y = targets(rows)
    order = np.argsort(-p, axis=1, kind="stable")
    margin = p[np.arange(len(y)), order[:, 0]] - p[np.arange(len(y)), order[:, 1]]
    report = {"top1": float((order[:, 0] == y).mean()), "top2": float((order[:, :2] == y[:, None]).any(1).mean()),
              "margin_mean": float(margin.mean()), "margin_median": float(np.median(margin)),
              "margin_p10_p90": np.quantile(margin, [.1, .9]).tolist(), "by_class": {}}
    for i, label in enumerate(LABELS):
        match = y == i
        own, other = p[match, i], p[~match, i]
        has_both = 0 < len(own) < len(p)
        precision, recall, _ = precision_recall_curve(match, p[:, i]) if has_both else (None, None, None)
        report["by_class"][label] = {
            "support": int(match.sum()), "prevalence": float(match.mean()),
            "actual_mean": float(own.mean()) if len(own) else None,
            "actual_median": float(np.median(own)) if len(own) else None,
            "not_actual_mean": float(other.mean()) if len(other) else None,
            "not_actual_median": float(np.median(other)) if len(other) else None,
            "mean_probability_vector": p[match].mean(axis=0).tolist() if len(own) else None,
            "auroc_ovr": roc_auc_score(match, p[:, i]) if has_both else None,
            "pr_auc_trapezoidal_ovr": auc(recall, precision) if has_both else None,
            "average_precision_ovr": average_precision_score(match, p[:, i]) if has_both else None,
        }
    return report


def add_baselines(rows, global_majority, scope_majority):
    y = [r["label"] for r in rows]
    summary = {**metrics(rows), "predicted_counts": dict(Counter(r["argmax_label"] for r in rows)),
               "balanced_accuracy": balanced_accuracy_score(y, [r["argmax_label"] for r in rows])}
    for name, label in (("global_train_majority", global_majority), ("scope_train_majority", scope_majority)):
        baseline = metrics([dict(r, argmax_label=label) for r in rows])
        summary[name] = {"label": label, **{k: baseline[k] for k in
                        ("accuracy", "macro_f1", "weighted_f1", "per_class", "confusion_rows_gold_cols_prediction")},
                         "balanced_accuracy": balanced_accuracy_score(y, [label] * len(y))}
    return summary


def compare_calibration(rows, temperature):
    x, y = logits(rows), targets(rows)
    result = {}
    for name, values in (("raw", np.array([[r[f"p_{c.lower()}"] for c in LABELS] for r in rows])),
                         ("temperature_scaled", calibrate(x, temperature))):
        m = metrics(with_probabilities(rows, values))
        result[name] = {k: m[k] for k in ("nll", "multiclass_brier", "ece_15_equal_width", "ece_bins")}
        result[name]["classwise"] = {c: class_ece(values[:, i], y == i) for i, c in enumerate(LABELS)}
    result["argmax_matches"] = int((x.argmax(1) == calibrate(x, temperature).argmax(1)).sum())
    result["rows"] = len(rows)
    return result


def figures(output, data, reports, calibration):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(10, 5.7), layout="constrained")
    for row, scope in enumerate(("all_six", "musique")):
        values = data["test"] if scope == "all_six" else [r for r in data["test"] if r["dataset"] == scope]
        for axis, label in zip(axes[row], LABELS, strict=True):
            for name, truth in (("Gold class", True), ("Other classes", False)):
                p = [r[f"p_{label.lower()}"] for r in values if (r["label"] == label) == truth]
                axis.hist(p, bins=np.linspace(0, 1, 21), weights=np.ones(len(p)) / len(p),
                          alpha=.55, label=f"{name} (n={len(p)})")
            axis.set(title=f"{scope.replace('_', ' ')} · P({label})", xlabel="Raw probability", ylabel="Fraction")
            axis.legend(fontsize=7)
    fig.savefig(output / "probability_distributions.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(12, 5.9), layout="constrained")
    for row, scope in enumerate(("all_six", "musique")):
        for axis, label in zip(axes[row], ("Top label", *LABELS), strict=True):
            axis.plot([0, 1], [0, 1], color=".65", linestyle="--", linewidth=1)
            for mode in ("raw", "temperature_scaled"):
                record = calibration["test"][scope][mode]
                if label == "Top label":
                    pairs = [(b["mean_confidence"], b["accuracy"]) for b in record["ece_bins"] if b["count"]]
                else:
                    pairs = [(b["probability"], b["observed"]) for b in record["classwise"][label]["bins"] if b["count"]]
                axis.plot(*zip(*pairs), marker="o", ms=3, label=mode.replace("_", " "))
            axis.set(xlim=(0, 1), ylim=(0, 1), title=f"{scope.replace('_', ' ')} · {label}",
                     xlabel="Predicted probability", ylabel="Observed fraction")
    axes[0, 0].legend(fontsize=7)
    fig.savefig(output / "reliability_diagram.png", dpi=170)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.4, 3.5), layout="constrained")
    for axis, scope in zip(axes, ("all_six", "musique"), strict=True):
        cm = np.array(reports["test"][scope]["confusion_rows_gold_cols_prediction"])
        axis.imshow(cm, cmap="Blues", vmin=0)
        for i, j in np.ndindex(cm.shape):
            axis.text(j, i, str(cm[i, j]), ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        axis.set(xticks=range(3), yticks=range(3), xticklabels=list(LABELS), yticklabels=list(LABELS),
                 title=f"{scope.replace('_', ' ')} · n={cm.sum()}", xlabel="Predicted", ylabel="Gold")
    fig.savefig(output / "confusion_matrix.png", dpi=170)
    plt.close(fig)


def audit_source(splits, manifest, training):
    upstream = upstream_path()
    sources, hashes, qa = load_sources(upstream)
    independently_prepared, counts, overlap = prepare(sources, qa)
    archived = {"data": sha256(upstream / "data.tar.gz"), "qa": sha256(upstream / "processed_data.tar.gz")}
    assert archived == {"data": manifest["dataset_archive_sha256"], "qa": manifest["official_qa_archive_sha256"]}
    assert hashes == manifest["official_members_sha256"] and counts == manifest["source_counts"]
    assert overlap == manifest["overlap_checks"] and independently_prepared == splits
    for a, b in combinations(splits, 2):
        for field in ("question_id", "normalized_question", "group"):
            assert {r[field] for r in splits[a]}.isdisjoint(r[field] for r in splits[b])
    qa_ids = {r["question_id"] for r in qa}
    qa_texts = {normalized(r["question"]) for r in qa}
    for rows in splits.values():
        assert qa_ids.isdisjoint(r["question_id"] for r in rows)
        assert qa_texts.isdisjoint(r["normalized_question"] for r in rows)
    history = list(read_jsonl(RESULTS / "training/updates.jsonl"))
    assert [r["update"] for r in history] == list(range(1, 487))
    assert sum(r["examples"] for r in history) == 3 * len(splits["train"])
    epochs = training["epochs_completed"]
    best = max(epochs, key=lambda e: (e["validation"]["macro_f1"], -e["validation"]["nll"]))
    assert best["epoch"] == training["best_epoch"] and best["adapter_sha256"] == training["best_adapter_sha256"]
    pilot = json.loads((RESULTS / "pilot/run.json").read_text())
    assert pilot["pilot_reload"]["max_label_logit_difference"] <= 1e-4
    assert training["device"] == "mps:0" and training["cpu_fallback"] == "disabled"
    env = training["runtime"]["pytorch_environment"]
    assert env["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    assert all(env[key] is None for key in ("PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO"))
    return {"archive_sha256": archived, "source_counts": counts, "overlap_checks": overlap,
            "official_qa_roster_size": len(qa), "completed_updates": len(history), "selected_epoch": best["epoch"],
            "selected_on": "validation macro_f1, ties lowest nll", "training_device": training["device"],
            "training_cpu_fallback": training["cpu_fallback"], "pilot_reload": pilot["pilot_reload"],
            "validation_by_epoch": [{**e["validation"], "epoch": e["epoch"]} for e in epochs]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=PHASE35)
    out = parser.parse_args().output
    out.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((SPLITS / "audit.json").read_text())
    training = json.loads((RESULTS / "training/run.json").read_text())
    splits = {s: list(read_jsonl(SPLITS / f"{s}.jsonl")) for s in PARTITIONS}
    assert [len(splits[s]) for s in PARTITIONS] == [2582, 369, 369, 369]
    assert all(sha256(SPLITS / f"{s}.jsonl") == manifest["locked_split_sha256"][s] for s in PARTITIONS)
    audit = audit_source(splits, manifest, training)
    adapter = chosen_adapter(training)
    before = json.loads((RESULTS / "evaluation/run.json").read_text())
    assert before["adapter_sha256"] == training["best_adapter_sha256"]
    model, tokenizer, ids, eos = load_classifier("fp32", adapter=adapter)
    assert dict(zip(LABELS, ids)) == training["label_ids"] and eos == training["eos_id"]
    model.eval()
    data = {}
    reloaded = {}
    for split in PARTITIONS:
        data[split] = score_rows(model, tokenizer, ids, splits[split], 12)
        assert all(r["full_vocab_token_id"] in ids and r["raw_first_step_argmax"] == r["argmax_label"] for r in data[split])
        if split in ("calibration", "test"):
            old = list(csv.DictReader((RESULTS / "evaluation" / f"{split}_predictions.csv").open()))
            for a, b in zip(old, data[split], strict=True):
                assert all(a[k] == b[k] for k in ("dataset", "question_id", "label", "argmax_label"))
            delta = max(abs(float(a[f"raw_{c.lower()}"]) - b[f"raw_{c.lower()}"])
                        for a, b in zip(old, data[split], strict=True) for c in LABELS)
            assert delta < 1e-3
            reloaded[split] = {"same_labels": len(old), "max_raw_logit_delta": delta}
        print(split, len(data[split]), "verified", flush=True)
    audit.update(adapter_sha256=training["best_adapter_sha256"], reload_comparison=reloaded,
                 label_ids=training["label_ids"], eos_id=eos, assessment_device="mps:0", cpu_fallback="disabled",
                 nonfinite_or_invalid_rows=0, observed_test_used_for_selection=False)
    t = fit_temperature(data["calibration"])
    reports, probability, calibration = {}, {}, {}
    distribution_rows, confusion = [], []
    for name, scored in data.items():
        reports[name], probability[name], calibration[name] = {}, {}, {}
        train = data["train"]
        majority = Counter(r["label"] for r in train).most_common(1)[0][0]
        for scope in ("all_six", *DATASETS):
            group = scored if scope == "all_six" else [r for r in scored if r["dataset"] == scope]
            domain = train if scope == "all_six" else [r for r in train if r["dataset"] == scope]
            if scope in ("all_six", "musique"):
                scope_majority = Counter(r["label"] for r in domain).most_common(1)[0][0]
                reports[name][scope] = add_baselines(group, majority, scope_majority)
                m = reports[name][scope]["confusion_rows_gold_cols_prediction"]
                confusion.extend({"split": name, "scope": scope, "gold": a, "prediction": b, "count": m[i][j]}
                                 for i, a in enumerate(LABELS) for j, b in enumerate(LABELS))
                probability[name][scope] = distribution(group)
                calibration[name][scope] = compare_calibration(group, t)
                assert calibration[name][scope]["argmax_matches"] == len(group)
            for c in LABELS:
                gold = sum(r["label"] == c for r in group)
                pred = sum(r["argmax_label"] == c for r in group)
                distribution_rows.append({"split": name, "scope": scope, "label": c, "rows": len(group),
                                          "gold_count": gold, "gold_fraction": gold / len(group),
                                          "predicted_count": pred, "predicted_fraction": pred / len(group)})
    per_question = []
    for split, rows in data.items():
        for row, p in zip(rows, calibrate(logits(rows), t), strict=True):
            per_question.append({"split": split, **{k: row[k] for k in ("dataset", "question_id", "label", "argmax_label")},
                                 **{f"{kind}_{c.lower()}": row[f"{kind}_{c.lower()}"] for kind in ("raw", "score", "p") for c in LABELS},
                                 **{f"calibrated_{c.lower()}": float(p[i]) for i, c in enumerate(LABELS)}})
    table(out / "class_distribution.csv", distribution_rows)
    table(out / "confusion_matrix.csv", confusion)
    table(out / "probability_analysis.csv", per_question)
    flush_json(out / "classification_metrics.json", {"created": now(), "audit": audit, "classification": reports,
                                                     "probability": probability})
    flush_json(out / "calibration_metrics.json", {"fit_split": "calibration", "fit_rows": len(data["calibration"]),
                                                "temperature": t, "comparisons": calibration})
    figures(out, data, reports, calibration)
    print("temperature", t, "report", out, flush=True)


if __name__ == "__main__":
    main()
