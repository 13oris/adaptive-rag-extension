#!/usr/bin/env python3
"""Summarize measured Development runs and export paired local outcomes for Phase 5."""
import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import fmean, median

from _local_m3 import flush_json
from _phase2 import read_jsonl, sha256
from _phase3 import write_jsonl
from audit_phase35 import table
from prepare_phase4 import PHASE4
from run_phase4 import LOCAL, MODES, OUTPUT, development, files_for
from smoke_test import text_digest

PUBLIC_FIELDS = (
    "qid", "split", "hop_count", "phase4_mode", "selected_strategy", "argmax_label", "p_a", "p_b", "p_c",
    "calibrated_a", "calibrated_b", "calibrated_c", "generated_answer", "status", "em", "f1",
    "classification_s", "retrieval_s", "generation_s", "strategy_end_to_end_s", "end_to_end_s", "retrieval_steps",
    "llm_calls", "input_tokens", "output_tokens", "official_step", "peak_mps_live_bytes", "peak_mps_driver_bytes",
    "peak_process_rss_bytes", "retry_count", "attempts", "device", "cpu_fallback", "ircot_termination",
    "started_at", "finished_at", "session_id", "generator_cycle",
)
NAMES = {"fixed_A": "No Retrieval", "fixed_B": "Single-step Retrieval", "fixed_C": "Multi-step IRCoT",
         "live_argmax": "Adaptive-RAG Argmax", "reused_argmax": "Argmax from fixed local outcomes"}


def measures(rows, mode, group):
    counts = Counter(r["selected_strategy"] for r in rows)
    genuine_latency = mode != "reused_argmax"
    values = {"mode": mode, "strategy": NAMES[mode], "hop": group, "n": len(rows),
              "passes": sum(r["status"] == "pass" for r in rows), "em": fmean(r["em"] for r in rows),
              "f1": fmean(r["f1"] for r in rows), "mean_latency_s": fmean(r["end_to_end_s"] for r in rows)
              if genuine_latency else None, "median_latency_s": median(r["end_to_end_s"] for r in rows)
              if genuine_latency else None}
    for k in ("retrieval_steps", "llm_calls", "input_tokens", "output_tokens", "classification_s",
              "retrieval_s", "generation_s"):
        values[f"mean_{k}"] = fmean(r[k] for r in rows)
    values["mean_total_tokens"] = values["mean_input_tokens"] + values["mean_output_tokens"]
    values.update({f"selected_{label}": counts[label] for label in "ABC"})
    return values


def charts(out, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    kinds = list(MODES)
    labels = ["No retrieval", "Single-step", "Multi-step IRCoT", "Live Argmax"]
    overall = {r["mode"]: r for r in summary if r["hop"] == "all"}
    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    fig_n = overall["fixed_A"]["n"]
    x = np.arange(len(kinds))
    for metric, offset, color in (("em", -.17, "#1d5185"), ("f1", .17, "#38a593")):
        ax.bar(x + offset, [overall[m][metric] for m in kinds], width=.31, label=metric.upper(), color=color)
    ax.set(xticks=x, xticklabels=labels, ylim=(0, 1), ylabel="Score",
           title=f"MuSiQue Development quality · {fig_n} questions")
    ax.legend(frameon=False)
    fig.savefig(out / "strategy_quality.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.4), layout="constrained")
    for metric, offset, color in (("mean", -.17, "#1d5185"), ("median", .17, "#38a593")):
        ax.bar(x + offset, [overall[m][f"{metric}_latency_s"] for m in kinds], width=.31,
               color=color, label=metric.capitalize())
    ax.set(xticks=x, xticklabels=labels, ylabel="Seconds · log scale", yscale="log",
           title=f"Measured MuSiQue Development latency · {fig_n} questions")
    ax.legend(frameon=False)
    fig.savefig(out / "strategy_latency.png", dpi=170)
    plt.close(fig)


def public_row(row):
    public = {k: row.get(k) for k in PUBLIC_FIELDS}
    public["question_sha256"] = text_digest(row["question"])
    public.update(
        failure_type=row["error"].split(":", 1)[0] if row.get("error") else None,
        host={key: {
            field: row[key].get(field) for field in (
                "memory_available_bytes", "swap_used_bytes", "pressure_level", "thermal_state",
            )} for key in ("pre_host", "post_host")},
    )
    return public


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--count", type=int, choices=(10, 30), default=30)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--manifest", type=Path, default=PHASE4 / "split_manifest.json")
    args = parser.parse_args()
    dev = development(args.manifest)[:args.count]
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    data = {m: [json.loads(p.read_text()) for _, _, p in files_for(m, dev)] for m in MODES}
    if any(r["phase4_mode"] != m or r["qid"] != entry["question_id"]
           for m, rows in data.items() for r, (entry, _) in zip(rows, dev, strict=True)):
        raise ValueError("The saved results differ from the locked experiment roster.")
    selected = [data[f"fixed_{r['argmax_label']}"][i] for i, r in enumerate(data["live_argmax"])]
    comparison = []
    for m, rows in {**data, "reused_argmax": selected}.items():
        comparison.append(measures(rows, m, "all"))
        comparison.extend(measures([r for r in rows if r["hop_count"] == h], m, h) for h in (2, 3, 4))
    paired = []
    for i, live in enumerate(data["live_argmax"]):
        paired.append({key: live[key] for key in (
            "qid", "question", "gold_answer", "gold_aliases", "split", "hop_count", "argmax_label",
            "classifier", "p_a", "p_b", "p_c", "calibrated_a", "calibrated_b", "calibrated_c",
        )} | {"counterfactual_fixed_strategies": {
            label: public_row(data[f"fixed_{label}"][i]) for label in "ABC"
        }, "live_argmax": public_row(live)})
    write_jsonl(LOCAL / f"phase5_development_paired_{args.count}.jsonl", paired)
    write_jsonl(LOCAL / f"dev_strategy_results_full_{args.count}.jsonl", [r for rows in data.values() for r in rows])
    write_jsonl(out / "dev_strategy_results.jsonl", [public_row(r) for rows in data.values() for r in rows])
    table(out / "baseline_summary.csv", comparison)
    charts(out, comparison)
    cls = json.loads((LOCAL / "classifier.json").read_text())
    sessions = {
        file.stem: json.loads(file.read_text()) for file in sorted((LOCAL / "sessions").glob("*.json"))
    }
    used = {r["session_id"] for group in data.values() for r in group}
    observed = [r for rows in data.values() for r in rows]
    swaps = [r[k]["swap_used_bytes"] for r in observed for k in ("pre_host", "post_host")]
    thermal = [r[k].get("thermal_state") for r in observed for k in ("pre_host", "post_host")]
    first_half = [r for r in data["fixed_C"][:args.count // 2] if r["status"] == "pass"]
    second_half = [r for r in data["fixed_C"][args.count // 2:] if r["status"] == "pass"]
    def perf_sample(rows):
        return {"median_s": median(r["end_to_end_s"] for r in rows),
                "median_generation_s_per_call": median(r["generation_s"] / r["llm_calls"] for r in rows)
                } if rows else None
    report = {
        "manifest_sha256": sha256(args.manifest),
        "rows_per_mode": args.count, "strategy_attempts": len(observed),
        "test_evaluation_count": 0, "failure_scoring": "EM and F1 zero; keep rows in denominator",
        "latency": "separate live QA run; measured batch-one classification plus measured selected strategy for live Argmax",
        "classifier": {k: v for k, v in cls.items() if k != "rows"},
        "sessions": {sid: sessions[sid] for sid in sorted(used)},
        "fixed_vs_live_answer_agreement": {
            "exact_answer": sum(a["generated_answer"] == b["generated_answer"] for a, b in zip(selected, data["live_argmax"], strict=True)),
            "same_em_f1": sum((a["em"], a["f1"]) == (b["em"], b["f1"]) for a, b in zip(selected, data["live_argmax"], strict=True)),
        },
        "max_sampled_mps_driver_bytes": max(r["peak_mps_driver_bytes"] or 0 for r in observed),
        "swap_used_bytes_min_max": [min(swaps), max(swaps)],
        "thermal_state_counts": dict(Counter(str(i) for i in thermal)),
        "post_question_pressure_levels": sorted({r["post_host"]["pressure_level"] for r in observed
                                                if r["post_host"]["pressure_level"] is not None}),
        "fixed_ircot_first_half": perf_sample(first_half),
        "fixed_ircot_second_half": perf_sample(second_half),
        "retry_count": sum(r["retry_count"] for r in observed),
    }
    flush_json(out / "run_summary.json", report)
    assert len(list(read_jsonl(out / "dev_strategy_results.jsonl"))) == 4 * args.count
    for r in comparison:
        if r["hop"] == "all":
            print(r)


if __name__ == "__main__":
    main()
