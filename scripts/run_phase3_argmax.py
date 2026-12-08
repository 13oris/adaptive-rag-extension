#!/usr/bin/env python3
"""Run one live Phase 2 strategy per frozen Phase 3 classifier prediction."""
import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path

from _local_m3 import MODELS, flush_json, now
from _phase2 import CORPUS_COUNT, ES_URL, LLM_URL, RETRIEVER_URL, WORK as PHASE2_WORK, read_jsonl, upstream_path
from _phase3 import LABELS, RESULTS
from smoke_test import LiveTransport, config, load_upstream, run_question

FIELDS = (
    "qid", "question", "gold_answer", "generated_answer", "selected_strategy", "p_a", "p_b", "p_c",
    "em", "f1", "retrieval_steps", "llm_calls", "official_step", "classification_s",
    "strategy_end_to_end_s", "end_to_end_s", "peak_mps_live_bytes", "peak_mps_driver_bytes",
    "peak_process_rss_bytes", "device", "cpu_fallback", "status", "error",
)


def validate_route(row):
    probabilities = [row[f"p_{label.lower()}"] for label in LABELS]
    if not all(math.isfinite(p) and 0 <= p <= 1 for p in probabilities) or not math.isclose(
        sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-6
    ):
        raise ValueError("Invalid saved A/B/C probabilities")
    if row["argmax_label"] != LABELS[max(range(3), key=probabilities.__getitem__)]:
        raise ValueError("Argmax does not match the classifier probabilities")
    if row["device"] != "mps:0" or row["cpu_fallback"] != "disabled" or row["classification_s"] is None:
        raise ValueError("Expected batch-size-one MPS classifier timings.")
    return probabilities


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--routes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    routes = list(read_jsonl(args.routes))
    route_meta = json.loads((args.routes.parent / "run.json").read_text())
    if route_meta["status"] != "pass":
        raise ValueError("Classifier phase did not complete.")
    upstream = upstream_path()
    transport = LiveTransport()
    if transport.http.get(ES_URL + "/musique/_count", timeout=20).json()["count"] != CORPUS_COUNT:
        raise ValueError("The full Phase 2 index must be available.")
    truth = {row["question_id"]: row for row in read_jsonl(PHASE2_WORK / "processed_data/musique/test_subsampled.jsonl")}
    roster = [truth[row["question_id"]] for row in routes]
    for prediction, row in zip(routes, roster, strict=True):
        if prediction["dataset"] != "musique" or prediction["question"] != row["question_text"]:
            raise ValueError("Classifier route roster disagrees with the fixed QA examples.")
        validate_route(prediction)
    aliases = json.loads((upstream / "official_evaluation/musique/.answer_aliases.json").read_text())
    runner, normalize = load_upstream(upstream, transport)
    study = {
        "started_at": now(), "status": "running", "classifier": route_meta,
        "generator": transport.http.get(LLM_URL + "/", timeout=30).json(),
        "retriever": transport.http.get(RETRIEVER_URL + "/", timeout=30).json(),
        "phase2_live_pipeline_commit": "d97ae9d", "prompt_budget": 6000,
    }
    transport.generate(model_name=MODELS["flan-t5-xl"][0], prompt="What is the capital of France?", max_length=8)
    study["generator_warmup"] = list(transport.events)
    flush_json(output / "run.json", study)
    roster_file = output / ".reader_roster.jsonl"
    roster_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in roster))
    initialized = {}
    results = []
    try:
        with (output / "argmax_results.jsonl").open("x", encoding="utf-8") as raw, (
            output / "argmax_summary.csv"
        ).open("x", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, FIELDS, extrasaction="ignore", lineterminator="\n")
            writer.writeheader()
            for prediction, row in zip(routes, roster, strict=True):
                label = prediction["argmax_label"]
                if label not in initialized:
                    settings = config(upstream, label, 6000)
                    reader = runner.load_reader(None, settings)
                    examples = {item["qid"]: item for item in reader.read_examples(roster_file)}
                    decomposer, _ = runner.build_decomposer_and_models(settings)
                    initialized[label] = (settings, examples, decomposer)
                settings, examples, decomposer = initialized[label]
                print(f"Argmax {label} on {prediction['question_id']}", flush=True)
                result = run_question(
                    label, row, examples[row["question_id"]], decomposer, settings,
                    transport, upstream, aliases, normalize,
                )
                strategy_time = result["end_to_end_s"]
                classification_time = prediction["classification_s"]
                def phase_peak(metric):
                    return max(
                        prediction["memory_before"][metric], prediction["memory_after"][metric],
                        result.get("peak_" + metric, 0) or 0,
                    )
                result.update({
                    "selection_mode": "argmax", "classifier": prediction,
                    "classifier_probabilities": {x: prediction[f"p_{x.lower()}"] for x in LABELS},
                    "classification_s": classification_time, "strategy_end_to_end_s": strategy_time,
                    "end_to_end_s": classification_time + strategy_time,
                    "peak_mps_live_bytes": phase_peak("mps_live_bytes"),
                    "peak_mps_driver_bytes": phase_peak("mps_driver_bytes"),
                    "peak_process_rss_bytes": max(
                        prediction["memory_before"]["peak_rss_bytes"], prediction["memory_after"]["peak_rss_bytes"],
                        result.get("peak_process_rss_bytes", 0) or 0,
                    ),
                    **{f"p_{x.lower()}": prediction[f"p_{x.lower()}"] for x in LABELS},
                })
                results.append(result)
                raw.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                raw.flush()
                writer.writerow(result)
                csv_file.flush()
                print(result["status"], result["generated_answer"], result["retrieval_steps"],
                      result.get("error", ""), flush=True)
    finally:
        roster_file.unlink(missing_ok=True)
        finished = now()
        study.update(
            finished_at=finished, attempted=len(results), passed=sum(r["status"] == "pass" for r in results),
            cold_pipeline_wall_s=(datetime.fromisoformat(finished) - datetime.fromisoformat(
                route_meta["started_at"]
            )).total_seconds(),
        )
        study["status"] = "pass" if study["passed"] == len(routes) else "failed"
        flush_json(output / "run.json", study)
    if study["status"] != "pass":
        raise SystemExit("At least one Argmax-routed question failed. See the live trace.")


if __name__ == "__main__":
    main()
