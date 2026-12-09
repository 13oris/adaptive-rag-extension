#!/usr/bin/env python3
"""Score or run only the locked MuSiQue Development roster with resumable per-question results."""
import argparse
from collections import Counter
from copy import deepcopy
import fcntl
import json
import os
from pathlib import Path
import socket
from statistics import fmean, median
import subprocess
from time import perf_counter, sleep

from _local_m3 import MODELS, ROOT, command, flush_json, now
from _phase2 import CORPUS_COUNT, ES_URL, LLM_URL, RETRIEVER_URL, STRATEGIES, WORK, read_jsonl, sha256, upstream_path
from _phase3 import LABELS, RESULTS
from prepare_phase4 import PHASE4, SOURCE
from smoke_test import LiveTransport, config, load_upstream, run_question, text_digest

LOCAL = Path(os.environ.get("PHASE4_RUN", WORK.parent / "phase4")).resolve()
OUTPUT = Path(os.environ.get("PHASE4_OUTPUT", PHASE4)).resolve()
MODES = ("fixed_A", "fixed_B", "fixed_C", "live_argmax")
BUDGET = 6000
DRIVER_RECYCLE_FRACTION = 0.9


def development(manifest_path):
    roster = json.loads(manifest_path.read_text())
    if sha256(SOURCE) != roster["source_sha256"]:
        raise ValueError("MuSiQue source does not match the locked roster.")
    dev = roster["development"]
    ids = {r["question_id"] for r in dev}
    if len(ids) != 30 or ids.intersection(r["question_id"] for r in roster["test"]):
        raise ValueError("Invalid locked Development roster.")
    rows = {row["question_id"]: row for row in read_jsonl(SOURCE) if row["question_id"] in ids}
    return [(r, rows[r["question_id"]]) for r in dev]


def classify(dev):
    from audit_phase35 import PHASE35, calibrate, logits
    from phase3_classifier_inference import chosen_adapter, score_rows
    from _phase3_model import load_classifier

    fit_path = PHASE35 / "calibration_metrics.json"
    training_path = RESULTS / "training/run.json"
    fit, training = (json.loads(path.read_text()) for path in (fit_path, training_path))
    start = perf_counter()
    started = now()
    model, tokenizer, ids, _ = load_classifier("fp32", adapter=chosen_adapter(training))
    model.eval()
    load_s = perf_counter() - start
    warm = score_rows(model, tokenizer, ids, [
        {"dataset": "warmup", "question_id": "warmup", "question": "What is the capital of France?"}
    ], 1)[0]["classification_s"]
    rows = [{"dataset": "musique", "question_id": q["question_id"], "question": q["question_text"]} for _, q in dev]
    raw = score_rows(model, tokenizer, ids, rows, 1, measure_memory=True)
    out = {}
    for (entry, _), prediction, p in zip(dev, raw, calibrate(logits(raw), fit["temperature"]), strict=True):
        if LABELS[int(p.argmax())] != prediction["argmax_label"]:
            raise ValueError("Scalar calibration changed Argmax.")
        out[entry["question_id"]] = {
            **{k: v for k, v in prediction.items() if k not in ("question", "label")},
            "hop_count": entry["hop_count"], "split": "development",
            **{f"calibrated_{c.lower()}": float(p[i]) for i, c in enumerate(LABELS)},
        }
    flush_json(LOCAL / "classifier.json", {"status": "pass", "started_at": started, "finished_at": now(),
               "load_s": load_s, "warmup_s": warm, "rows": out, "adapter_sha256": training["best_adapter_sha256"],
               "calibration_file_sha256": sha256(fit_path), "temperature": fit["temperature"]})
    print(f"Classifier on MPS: {len(out)} questions, {dict(Counter(r['argmax_label'] for r in out.values()))}", flush=True)


def export_classifier():
    from audit_phase35 import table

    cache = json.loads((LOCAL / "classifier.json").read_text())
    table(OUTPUT / "classifier_probabilities.csv", [
        {k: v for k, v in row.items() if not k.startswith("memory_")} for row in cache["rows"].values()
    ])


def host():
    import psutil

    pressure = command("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    thermal = command("/usr/bin/osascript", "-l", "JavaScript", "-e",
                      'ObjC.import("Foundation"); $.NSProcessInfo.processInfo.thermalState')
    swap = psutil.swap_memory().used
    return {"time": now(), "memory_available_bytes": psutil.virtual_memory().available, "swap_used_bytes": swap,
            "pressure_level": int(pressure["stdout"]) if pressure["stdout"].isdigit() else None,
            "thermal_state": int(thermal["stdout"]) if thermal["stdout"].isdigit() else None,
            "thermal_probe": thermal}


def files_for(mode, entries):
    return [(entry, row, LOCAL / mode / f"{entry['question_id']}.json") for entry, row in entries]


def generator_ready(transport):
    service = transport.http.get(LLM_URL + "/", timeout=30).json()
    if service["device"] != "mps:0" or service["cpu_fallback"] != "disabled":
        raise ValueError("The live generator must use strict MPS.")
    transport.events.clear()
    transport.generate(model_name=MODELS["flan-t5-xl"][0], prompt="What is the capital of France?", max_length=8)
    return {"ready_at": now(), "service": service, "warmup": list(transport.events), "host": host()}


def recycle_generator(transport, reason):
    pid_file = WORK / "services/llm.pid"
    if not pid_file.exists():
        raise RuntimeError("Phase 4 memory maintenance needs the locally managed generator PID.")
    started = perf_counter()
    subprocess.run([ROOT / "scripts/stop_local_services.sh", "llm"], check=True)
    for _ in range(30):
        with socket.socket() as client:
            client.settimeout(1)
            if client.connect_ex(("127.0.0.1", 8010)) != 0:
                break
        sleep(1)
    else:
        raise RuntimeError("The owned local generator did not release its port.")
    subprocess.run([ROOT / "scripts/start_local_services.sh", "llm"], cwd=ROOT, check=True)
    details = generator_ready(transport)
    details.update(reason=reason, restart_and_warmup_wall_s=perf_counter() - started)
    print("Generator recycled:", reason, flush=True)
    return details


def run_live(plan, dev, manifest_path):
    classifier = json.loads((LOCAL / "classifier.json").read_text())
    predictions = classifier["rows"]
    if set(predictions) != {r["question_id"] for r, _ in dev}:
        raise ValueError("Classifier roster does not match Development.")
    manifest_hash = sha256(manifest_path)
    upstream = upstream_path()
    transport = LiveTransport()
    if transport.http.get(ES_URL + "/musique/_count", timeout=20).json()["count"] != CORPUS_COUNT:
        raise ValueError("Phase 2 index count differs.")
    batches = [(mode, files_for(mode, dev[:count])) for mode, count in plan]
    sessions = {p.stem: json.loads(p.read_text())["configuration"]
                for p in (LOCAL / "sessions").glob("*.json")}
    for mode, files in batches:
        for entry, _, path in files:
            if path.exists():
                row = json.loads(path.read_text())
                parent = sessions[row["session_id"]]
                if (row["qid"], row["phase4_mode"], parent["manifest_sha256"], parent["classifier_digest"]) != (
                    entry["question_id"], mode, manifest_hash, classifier["adapter_sha256"]
                ):
                    raise ValueError(f"Previously recorded result has different inputs: {path.name}")
    if all(path.exists() for _, files in batches for _, _, path in files):
        print("All requested records already persisted.", flush=True)
        return
    aliases = json.loads((upstream / "official_evaluation/musique/.answer_aliases.json").read_text())
    runner, normalize = load_upstream(upstream, transport)
    roster_file = LOCAL / "private_dev_reader.jsonl"
    roster_file.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for _, row in dev))
    extends_pilot = any(count > 10 for _, count in plan) and bool(sessions)
    ready = (recycle_generator(transport, "fresh generator before expanding the pilot")
             if extends_pilot else generator_ready(transport))
    run = {"started_at": now(), "status": "running", "configuration": {
        "upstream": json.loads(manifest_path.read_text())["upstream"], "manifest_sha256": manifest_hash,
        "classifier_digest": classifier["adapter_sha256"], "temperature": classifier["temperature"],
        "generator_revision": MODELS["flan-t5-xl"][1], "prompt_set": 1, "budget": BUDGET,
        "retrieval_top_k": {"A": 0, "B": 15, "C": 6}, "max_global_paragraphs": 15,
        "ircot_max_retrieval": 10, "decoding": "Phase 2 greedy, max 200 generation tokens",
        "generator_recycle_driver_fraction": DRIVER_RECYCLE_FRACTION},
        "generator": ready["service"], "retriever": transport.http.get(RETRIEVER_URL + "/", timeout=30).json(),
        "warmup": ready["warmup"], "generator_cycles": [ready],
        "initial_host": host(), "plan": plan}
    stamp = run["started_at"].replace(":", "-")
    run_path = LOCAL / "sessions" / f"{stamp}.json"
    flush_json(run_path, run)
    initial_swap = run["initial_host"]["swap_used_bytes"]
    settings = {}
    recycle_reason = None
    try:
        for mode, files in batches:
            for entry, row, path in files:
                if path.exists():
                    continue
                if recycle_reason:
                    run["generator_cycles"].append(recycle_generator(transport, recycle_reason))
                    flush_json(run_path, run)
                    recycle_reason = None
                qid = row["question_id"]
                prediction = predictions[qid]
                arm = prediction["argmax_label"] if mode == "live_argmax" else mode[-1]
                if arm not in settings:
                    cfg = config(upstream, arm, BUDGET)
                    reader = runner.load_reader(None, cfg)
                    examples = {x["qid"]: x for x in reader.read_examples(roster_file)}
                    if set(examples) != set(predictions):
                        raise ValueError("The pinned reader changed the roster.")
                    decomposer, _ = runner.build_decomposer_and_models(cfg)
                    settings[arm] = (cfg, examples, decomposer)
                cfg, examples, decomposer = settings[arm]
                print(now(), mode, qid, arm, flush=True)
                before = host()
                attempts = []
                for attempt in (1, 2):
                    # Upstream IRCoT appends to its input's nested paragraph and title lists.
                    example = deepcopy(examples[qid])
                    result = run_question(arm, row, example, decomposer, cfg, transport, upstream, aliases, normalize)
                    attempts.append(result)
                    if result["status"] == "pass" or not str(result.get("error", "")).startswith("RuntimeError: Local LLM transport failed:"):
                        break
                    if attempt == 1:
                        try:
                            transport.http.get(LLM_URL + "/", timeout=10).raise_for_status()
                        except Exception:
                            break
                after = host()
                result = dict(attempts[-1])
                if result["status"] != "pass":
                    result.update(em=0.0, f1=0.0)
                strategy_s = sum(a["end_to_end_s"] for a in attempts)
                classification_s = prediction["classification_s"]
                combined_s = strategy_s + classification_s if mode == "live_argmax" else strategy_s
                probability_keys = ("p_a", "p_b", "p_c", "calibrated_a", "calibrated_b", "calibrated_c", "argmax_label")
                result.update(
                    phase4_mode=mode, split="development", hop_count=entry["hop_count"],
                    selection_mode="argmax" if mode == "live_argmax" else "forced", session_id=stamp,
                    attempts=len(attempts), retry_count=len(attempts) - 1,
                    generator_cycle=len(run["generator_cycles"]),
                    earlier_failed_attempts=attempts[:-1], finished_at=now(),
                    pre_host=before, post_host=after, classifier=prediction,
                    classifier_probabilities={c: prediction[f"p_{c.lower()}"] for c in LABELS},
                    **{k: prediction[k] for k in probability_keys},
                    classification_s=classification_s, strategy_end_to_end_s=strategy_s, end_to_end_s=combined_s,
                )
                for name in ("retrieval_steps", "llm_calls", "input_tokens", "output_tokens", "retrieval_s", "generation_s"):
                    result[name] = sum(a[name] for a in attempts)
                for name in ("peak_mps_live_bytes", "peak_mps_driver_bytes", "peak_process_rss_bytes"):
                    observed = [a[name] for a in attempts if a[name] is not None]
                    if mode == "live_argmax":
                        key = {"peak_mps_live_bytes": "mps_live_bytes", "peak_mps_driver_bytes": "mps_driver_bytes",
                               "peak_process_rss_bytes": "peak_rss_bytes"}[name]
                        observed.extend(prediction[f"memory_{boundary}"][key] for boundary in ("before", "after"))
                    result[name] = max(observed) if observed else None
                flush_json(path, result)
                print(result["status"], round(combined_s, 2), f"attempts={len(attempts)}", flush=True)
                level, swap = after["pressure_level"], after["swap_used_bytes"]
                if level == 4 or (level == 2 and swap - initial_swap > 4 * 2**30):
                    raise RuntimeError("macOS memory pressure guard stopped the batch after persisting the result.")
                recommended = run["generator_cycles"][-1]["service"]["load"]["after_load"]["mps_recommended_max_bytes"]
                driver = result["peak_mps_driver_bytes"]
                if driver is not None and driver >= DRIVER_RECYCLE_FRACTION * recommended:
                    recycle_reason = f"row {qid} reached {driver / recommended:.1%} of the recommended MPS working set"
        run["status"] = "pass"
    except BaseException as error:
        run.update(status="stopped", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        run.update(finished_at=now(), final_host=host())
        flush_json(run_path, run)


def pilot_telemetry(dev):
    report = {}
    measured = {}
    for mode in MODES:
        rows = [json.loads(p.read_text()) for _, _, p in files_for(mode, dev[:10])]
        measured[mode] = rows
        times = [r["end_to_end_s"] for r in rows]
        report[mode] = {"rows": len(rows), "successful": sum(r["status"] == "pass" for r in rows),
                        "total_s": sum(times), "median_s": median(times)}
    rows = [r for mode in MODES for r in measured[mode]]
    pressure = [r["post_host"]["pressure_level"] for r in rows]
    thermal = [r["post_host"].get("thermal_state") for r in rows]
    swap = [r["post_host"]["swap_used_bytes"] for r in rows]
    driver = [r["peak_mps_driver_bytes"] for r in rows if r["peak_mps_driver_bytes"] is not None]
    allow = 4 not in pressure and 3 not in thermal and all(report[m]["successful"] >= 9 for m in MODES)
    classifier = json.loads((LOCAL / "classifier.json").read_text())["rows"]
    remaining = Counter(classifier[entry["question_id"]]["argmax_label"] for entry, _ in dev[10:])
    per_arm = {}
    for arm in LABELS:
        latencies = [r["end_to_end_s"] for r in measured["live_argmax"]
                     if r["status"] == "pass" and r["selected_strategy"] == arm]
        per_arm[arm] = fmean(latencies) if latencies else report[f"fixed_{arm}"]["total_s"] / 10
    estimate = len(dev[10:]) * sum(report[f"fixed_{arm}"]["total_s"] / 10 for arm in LABELS)
    estimate += sum(count * per_arm[arm] for arm, count in remaining.items())
    summary = {"result": report, "post_question_pressure_levels": sorted(set(n for n in pressure if n is not None)),
               "post_question_thermal_states": sorted(set(n for n in thermal if n is not None)),
               "maximum_post_question_swap_bytes": max(swap), "maximum_sampled_driver_bytes": max(driver, default=0),
               "estimated_remaining_inference_s": estimate, "remaining_argmax_counts": dict(remaining),
               "expanded_after_pilot": allow}
    flush_json(OUTPUT / "pilot_telemetry.json", summary)
    print(json.dumps(summary), flush=True)
    return allow


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("classify", "live", "pilot"))
    p.add_argument("--manifest", type=Path, default=PHASE4 / "split_manifest.json")
    p.add_argument("--count", type=int, choices=(10, 30), default=30)
    args = p.parse_args()
    LOCAL.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dev = development(args.manifest)
    with (LOCAL / "run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "classify":
            if not (LOCAL / "classifier.json").exists():
                classify(dev)
            export_classifier()
        elif args.action == "pilot":
            if not pilot_telemetry(dev):
                raise SystemExit("Pilot issues need investigation before expansion.")
        else:
            run_live([(m, args.count) for m in MODES], dev, args.manifest)


if __name__ == "__main__":
    main()
