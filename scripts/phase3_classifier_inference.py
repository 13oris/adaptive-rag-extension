#!/usr/bin/env python3
"""Extract local T5-Large A/B/C probabilities and evaluate a frozen LoRA adapter."""
import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support

from _local_m3 import flush_json, memory, now
from _phase2 import read_jsonl, sha256
from _phase3 import LABELS, RESULTS, SPLITS, WORK, write_jsonl
from adaptive_rag_extension.classifier import score_batch

from _phase3_model import as_probabilities, encode, generation_scores, load_classifier, torch

FIELDS = (
    "dataset", "question_id", "label", "argmax_label", "p_a", "p_b", "p_c",
    "score_a", "score_b", "score_c", "raw_a", "raw_b", "raw_c", "full_vocab_token_id",
    "input_tokens", "batch_size", "batch_latency_s", "classification_s", "device", "cpu_fallback",
)


def chosen_adapter(trained):
    if trained["status"] != "pass" or "best_adapter" not in trained:
        raise ValueError("Full training has not selected a usable adapter.")
    directory = WORK / "adapters" / trained["config"]["adapter_run"] / trained["best_adapter"]
    if sha256(directory / "adapter_model.safetensors") != trained["best_adapter_sha256"]:
        raise ValueError("Selected adapter SHA-256 differs from the frozen training report.")
    return directory


def score_rows(model, tokenizer, label_ids, items, batch_size, *, measure_memory=False):
    predictions = []
    with torch.inference_mode():
        for offset in range(0, len(items), batch_size):
            subset = items[offset:offset + batch_size]
            m0 = memory(torch, host=True) if measure_memory else None
            torch.mps.synchronize()
            start = perf_counter()
            inputs = encode(tokenizer, [row["question"] for row in subset])
            scores, raw, emitted = generation_scores(model, inputs, label_ids)
            probabilities = as_probabilities(scores)
            torch.mps.synchronize()
            elapsed = perf_counter() - start
            m1 = memory(torch, host=True) if measure_memory else None
            for row, p, s, r, token, n in zip(
                subset, probabilities.cpu().tolist(), scores.cpu().tolist(), raw.cpu().tolist(),
                emitted.cpu().tolist(), inputs["attention_mask"].sum(dim=1).cpu().tolist(), strict=True,
            ):
                winner = int(np.argmax(p))
                result = {
                    "dataset": row["dataset"], "question_id": row["question_id"], "label": row.get("label"),
                    "argmax_label": LABELS[winner], "full_vocab_token_id": token, "input_tokens": n,
                    "batch_size": len(subset), "batch_latency_s": elapsed,
                    "classification_s": elapsed if len(subset) == 1 else None,
                    "device": "mps:0", "cpu_fallback": "disabled",
                    "raw_first_step_argmax": LABELS[int(np.argmax(r))],
                }
                for key, vector in (("p", p), ("score", s), ("raw", r)):
                    result.update({f"{key}_{label.lower()}": value for label, value in zip(LABELS, vector, strict=True)})
                if measure_memory:
                    result.update(memory_before=m0, memory_after=m1, question=row["question"])
                predictions.append(result)
            if (offset // batch_size + 1) % 4 == 0:
                torch.mps.empty_cache()
    return predictions


def metrics(rows):
    actual = np.array([LABELS.index(row["label"]) for row in rows])
    predicted = np.array([LABELS.index(row["argmax_label"]) for row in rows])
    p = np.array([[row[f"p_{label.lower()}"] for label in LABELS] for row in rows], dtype=np.float64)
    y = np.eye(3)[actual]
    if not np.allclose(p.sum(axis=1), 1.0, atol=1e-6, rtol=0):
        raise ValueError("Unnormalized predictions.")
    precision, recall, f1, support = precision_recall_fscore_support(
        actual, predicted, labels=[0, 1, 2], zero_division=0,
    )
    confidence = p.max(axis=1)
    confidence_bin = np.minimum((confidence * 15).astype(int), 14)
    calibration, ece = [], 0.0
    for index in range(15):
        mask = confidence_bin == index
        count = int(mask.sum())
        accuracy_bin = float((actual[mask] == predicted[mask]).mean()) if count else None
        confidence_mean = float(confidence[mask].mean()) if count else None
        if count:
            ece += count / len(rows) * abs(accuracy_bin - confidence_mean)
        calibration.append({"lo": index / 15, "hi": (index + 1) / 15, "count": count,
                            "accuracy": accuracy_bin, "mean_confidence": confidence_mean})
    return {
        "rows": len(rows), "accuracy": float(accuracy_score(actual, predicted)),
        "macro_f1": float(f1.mean()), "weighted_f1": float(np.average(f1, weights=support)),
        "per_class": {label: {
            "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
            "support": int(support[i]),
        } for i, label in enumerate(LABELS)},
        "confusion_rows_gold_cols_prediction": confusion_matrix(actual, predicted, labels=[0, 1, 2]).tolist(),
        "nll": float(-np.log(np.clip(p[np.arange(len(rows)), actual], 1e-15, 1.0)).mean()),
        "multiclass_brier": float(np.square(p - y).sum(axis=1).mean()),
        "ece_15_equal_width": float(ece), "ece_bins": calibration,
    }


def write_predictions(path, rows):
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_metrics_csv(path, overall, datasets):
    metrics_fields = (
        "rows", "accuracy", "macro_f1", "weighted_f1", "nll", "multiclass_brier", "ece_15_equal_width",
    )
    class_fields = ("precision", "recall", "f1", "support")
    fields = ["scope", *metrics_fields, *(f"{label}_{field}" for label in LABELS for field in class_fields)]
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fields, lineterminator="\n")
        writer.writeheader()
        for scope, result in {"all_six": overall, **datasets}.items():
            row = {"scope": scope, **{field: result[field] for field in metrics_fields}}
            row.update({
                f"{label}_{field}": result["per_class"][label][field]
                for label in LABELS for field in class_fields
            })
            writer.writerow(row)


def reference_check(model, tokenizer, inputs, predictions):
    by_key = {(row["dataset"], row["question_id"]): row for row in predictions}
    subset = []
    for dataset in sorted({row["dataset"] for row in inputs}):
        subset.extend([row for row in inputs if row["dataset"] == dataset][:2])
    comparisons = []
    # Use the existing implementation of upstream generation and first-token A/B/C scoring.
    reference = list(score_batch(model, tokenizer, [row["question"] for row in subset], "mps"))
    for item, (original, _) in zip(subset, reference, strict=True):
        result = by_key[(item["dataset"], item["question_id"])]
        comparisons.append({
            "dataset": item["dataset"], "question_id": item["question_id"],
            "original_first_token_argmax": original["classifier_prediction"],
            "local_argmax": result["argmax_label"],
            "max_probability_delta": max(
                abs(original[f"classifier_probability_{label.lower()}"] - result[f"p_{label.lower()}"])
                for label in LABELS
            ),
        })
    return comparisons


def figures(output, train_report, overall, musique, training_path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(1, 2, figsize=(8.2, 3.7), layout="constrained")
    for axis, title, result in zip(axes, ("All six datasets", "MuSiQue"), (overall, musique), strict=True):
        cm = np.array(result["confusion_rows_gold_cols_prediction"])
        axis.imshow(cm, cmap="Blues", vmin=0, vmax=max(1, cm.max()))
        for i in range(3):
            for j in range(3):
                axis.text(j, i, str(cm[i, j]), ha="center", va="center",
                          color="white" if cm[i, j] > 0.55 * cm.max() else "#15233d")
        axis.set(xticks=range(3), yticks=range(3), xticklabels=list(LABELS), yticklabels=list(LABELS),
                 xlabel="Predicted label", ylabel="Gold label", title=f"{title} (n={result['rows']})")
    figure.savefig(output / "confusion_matrix.png", dpi=180)
    plt.close(figure)

    points = list(read_jsonl(training_path / "updates.jsonl"))
    losses = np.array([row["loss"] for row in points])
    steps = np.array([row["update"] for row in points])
    figure, axis = plt.subplots(figsize=(8.2, 4.2), layout="constrained")
    axis.plot(steps, losses, alpha=0.30, color="#3d74a5", label="Optimizer update")
    window = 15
    if len(points) >= window:
        axis.plot(steps[window - 1:], np.convolve(losses, np.ones(window) / window, mode="valid"),
                  color="#16466f", label=f"{window}-update mean")
    best_at = sum(row["updates"] for row in train_report["epochs_completed"][:train_report["best_epoch"]])
    axis.axvline(best_at, color="#ad4936", linestyle="--", label="Selected checkpoint")
    axis.set(xlabel="Optimizer update", ylabel="Train cross-entropy", title="T5-Large LoRA on Adaptive-RAG labels")
    axis.legend(frameon=False)
    figure.savefig(output / "loss_curve.png", dpi=180)
    plt.close(figure)


def evaluate(args, trained, model, tokenizer, label_ids, report):
    sources = {}
    manifest = json.loads((SPLITS / "audit.json").read_text())
    for split in ("calibration", "test"):
        path = SPLITS / f"{split}.jsonl"
        if sha256(path) != manifest["locked_split_sha256"][split]:
            raise ValueError(f"Locked {split} file has changed.")
        rows = list(read_jsonl(path))
        predictions = score_rows(model, tokenizer, label_ids, rows, args.batch_size)
        write_predictions(args.output / f"{split}_predictions.csv", predictions)
        sources[split] = (rows, predictions)
    xs, pred = sources["test"]
    groups = {dataset: [row for row in pred if row["dataset"] == dataset]
              for dataset in sorted({row["dataset"] for row in pred})}
    classifiers = {dataset: metrics(rows) for dataset, rows in groups.items()}
    reference = reference_check(model, tokenizer, xs, pred)
    decoded_outside = sum(row["full_vocab_token_id"] not in label_ids for row in pred)
    agreement = sum(row["argmax_label"] == row["raw_first_step_argmax"] for row in pred)
    overall = metrics(pred)
    report.update(
        overall=overall, musique=classifiers["musique"], by_dataset=classifiers,
        calibration_export_only={"rows": len(sources["calibration"][1]), "fitted_temperature": None},
        raw_to_generation_argmax_matches=agreement, generated_full_vocab_token_outside_abc=decoded_outside,
        original_reference_matches=sum(r["local_argmax"] == r["original_first_token_argmax"] for r in reference),
        original_reference_count=len(reference), original_reference=reference,
        max_probability_sum_error=max(abs(sum(row[f"p_{x.lower()}"] for x in LABELS) - 1) for row in pred),
    )
    if report["original_reference_matches"] != len(reference) or agreement != len(pred):
        raise ValueError("A/B/C ranking disagrees with the original generation procedure.")
    write_metrics_csv(args.output / "metrics_summary.csv", overall, classifiers)
    figures(args.output, trained, overall, classifiers["musique"], args.training_run.parent)


def route(args, model, tokenizer, label_ids, report):
    if args.question:
        items = [{"dataset": "manual", "question_id": str(i), "question": text}
                 for i, text in enumerate(args.question, 1)]
    else:
        phase2 = json.loads((RESULTS.parent / "phase2/smoke_test_run.json").read_text())
        qids = phase2["selected_qids"]
        untouched = {r["question_id"]: r for r in read_jsonl(SPLITS / "excluded_final_qa.jsonl")
                     if r["dataset"] == "musique"}
        items = [untouched[qid] for qid in qids]
    predictions = score_rows(model, tokenizer, label_ids, items, 1, measure_memory=True)
    write_jsonl(args.output / "routes.jsonl", predictions)
    report.update(rows=len(predictions), end_to_end_qa_roster=[r["question_id"] for r in predictions])
    for row in predictions:
        print(row["question_id"], row["argmax_label"], *(round(row[f"p_{label.lower()}"], 6) for label in LABELS))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("evaluate", "route"))
    parser.add_argument("--training-run", type=Path, default=RESULTS / "training/run.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=24)
    parser.add_argument("--question", action="append", help="Score one or more manually supplied questions.")
    args = parser.parse_args()
    if args.question and args.mode != "route":
        parser.error("--question requires route mode")
    if args.batch_size < 1:
        parser.error("batch size must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    trained = json.loads(args.training_run.read_text())
    directory = chosen_adapter(trained)
    manifest = json.loads((SPLITS / "audit.json").read_text())
    if any(manifest["locked_split_sha256"].get(name) != digest
           for name, digest in trained["locked_split_sha256"].items()):
        raise ValueError("The inferred split manifest differs from training.")
    report = {"started_at": now(), "mode": args.mode, "status": "running",
              "model_type": "locally trained LoRA", "adapter_sha256": trained["best_adapter_sha256"],
              "best_epoch": trained["best_epoch"], "precision": trained["config"]["precision"],
              "device": "mps:0", "cpu_fallback": "disabled", "before_load": memory(torch, host=True)}
    start = perf_counter()
    try:
        model, tokenizer, label_ids, eos = load_classifier(report["precision"], adapter=directory)
        model.eval()
        report.update(load_s=perf_counter() - start, label_token_ids=dict(zip(LABELS, label_ids, strict=True)),
                      decoder_start_id=model.config.decoder_start_token_id, eos_id=eos, after_load=memory(torch, host=True))
        warm = score_rows(model, tokenizer, label_ids, [
            {"dataset": "warmup", "question_id": "warmup", "question": "What is the capital of France?"}
        ], 1)
        report["warmup_s"] = warm[0]["classification_s"]
        if args.mode == "evaluate":
            evaluate(args, trained, model, tokenizer, label_ids, report)
        else:
            route(args, model, tokenizer, label_ids, report)
        report["status"] = "pass"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(finished_at=now(), final_memory=memory(torch, host=True))
        flush_json(args.output / "run.json", report)


if __name__ == "__main__":
    main()
