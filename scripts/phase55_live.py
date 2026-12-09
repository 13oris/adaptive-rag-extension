"""Export locked Phase 5.5 plans and score completed paired CUDA or sealed MPS runs."""
import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

from _phase2 import sha256
from _phase5_analysis import Data, paired_bootstrap, summarize
from _phase55_analysis import decisions
from _phase55_data import LIVE
from adaptive_rag_extension.cost_router import ARMS, CostRouter
from adaptive_rag_extension.io import index, read_json, read_lines, write_csv, write_json, write_rows
from colab_rosters import HISTORICAL, NEW
from colab_runs import frozen_run, key
from phase6_live import posteriors, read_protocol
from run_phase55 import MPS_INTEROP, POLICY, read_frozen


def roster(path, spec, device):
    signature = sha256(path)
    expected = spec["live_manifest_sha256"] if device == "cuda" else spec["sealed_mps_manifest_sha256"]
    if signature != expected:
        raise ValueError("Run roster differs from the policy lock.")
    questions = index(read_json(path)["questions"], key)
    sizes = {NEW: 100, HISTORICAL: 200} if device == "cuda" else {"sealed_mps": 30}
    if Counter(r["observation"] for r in questions.values()) != sizes:
        raise ValueError("Unexpected roster observation counts.")
    return questions, signature


def export(args, spec, routes, sources, questions, manifest, commit):
    contract = {"kind": "phase55_policy_plans", "policy_commit": commit, "policy_sha256": sha256(POLICY),
                "manifest_sha256": manifest, "posteriors": sources, "questions": len(questions)}
    frozen_run(args.output, contract)
    for name in ("raw_argmax", *spec["routes"]):
        route = spec["routes"].get(name)
        router = CostRouter(route["loss"], spec["cost"], route["lambda"]) if route else None
        write_rows(args.output / f"{name}.jsonl",
                   ({"dataset": d, "question_id": q, "strategy": router.route(routes[d, q]["raw"]).strategy
                     if router else routes[d, q]["argmax"]} for d, q in sorted(questions)))
    print(f"Exported locked Phase 5.5 plans for {len(questions)} questions.")


def paired_rows(folder, device, manifest, questions):
    runs, signatures = {}, {}
    for dataset in sorted({d for d, _ in questions}):
        source = folder / dataset / "fixed"
        metadata, signature = read_protocol(source)
        if (metadata["kind"] != "live_bm25" or metadata["device"] != device
                or metadata["manifest_sha256"] != manifest or metadata["mode"] != "fixed"):
            raise ValueError(f"Unexpected locked Live result protocol: {dataset}")
        signatures[dataset] = signature
        for r in read_lines(source / "results.jsonl"):
            q, arm = (dataset, r["qid"]), r["selected_strategy"]
            if (q not in questions or (q, arm) in runs or arm not in tuple(ARMS)
                    or r["dataset"] != dataset or r["mode"] != "fixed" or r["protocol_sha256"] != signature
                    or r["observation"] != questions[q]["observation"]
                    or hashlib.sha256(r["question"].encode()).hexdigest() != questions[q]["question_sha256"]
                    or r["status"] not in ("pass", "failed")
                    or not all(0 <= r[m] <= 1 for m in ("em", "f1"))
                    or (r["status"] == "failed" and (r["em"] or r["f1"]))):
                raise ValueError(f"Unexpected or duplicated paired strategy row: {q}/{arm}")
            runs[q, arm] = {**r, "strategy_end_to_end_s": r.get("strategy_end_to_end_s", r["end_to_end_s"])}
    if set(runs) != {(q, a) for q in questions for a in ARMS}:
        raise ValueError(f"Expected {3*len(questions)} terminal rows across full triplets, got {len(runs)}.")
    return runs, signatures


def paired(args, spec, routes, sources, questions, manifest, commit):
    runs, signatures = paired_rows(args.runs_root, args.device, manifest, questions)
    frozen_run(args.output, {"kind": "phase55_paired", "policy_commit": commit, "policy_sha256": sha256(POLICY),
                             "manifest_sha256": manifest, "fixed_protocols": signatures, "posteriors": sources})
    metrics, intervals, failures = [], [], {}
    for observation in sorted({entry["observation"] for entry in questions.values()}):
        rows = [{**entry, **routes[q], "strategies": {a: runs[q, a] for a in ARMS}}
                for q, entry in sorted(questions.items()) if entry["observation"] == observation]
        failures[observation] = {a: sum(r["strategies"][a]["status"] == "failed" for r in rows) for a in ARMS}
        data = Data(rows, live=True)
        selected = decisions(data, spec)
        group = [{"observation": observation, **r} for r in summarize(data, selected)]
        write_csv(args.output / f"metrics_{observation}.csv", group, lineterminator="\n")
        metrics.extend(group)
        draws = paired_bootstrap(data, selected)
        for ref in ("frozen_zero_one_cost", "budget_fixed_mixture", "probability_shuffled"):
            draws += paired_bootstrap(data, {p: selected[p] for p in (ref, "hybrid")}, reference=ref)
        intervals.extend({"observation": observation, **{k: v if not isinstance(v, float) or math.isfinite(v) else None
                                                           for k, v in r.items()}} for r in draws)
    write_csv(args.output / "metrics.csv", metrics, lineterminator="\n")
    write_csv(args.output / "bootstrap.csv", intervals, lineterminator="\n")
    write_json(args.output / "evaluation_metadata.json", {**spec["evaluation"], "failures": failures,
                                                           "device": args.device, "scored": len(questions)})
    print(f"Scored paired {args.device} results for {len(questions)} questions, grouped by observation status.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("plan", "paired"))
    parser.add_argument("--device", choices=("cuda", "mps"), required=True)
    parser.add_argument("--policy-commit", required=True)
    parser.add_argument("--routes-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path)
    parser.add_argument("--dataset", action="append")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    frozen, commit = read_frozen(args.policy_commit)
    manifest_path = LIVE if args.device == "cuda" else MPS_INTEROP
    questions, manifest = roster(manifest_path, frozen, args.device)
    if args.action == "plan" and args.dataset:
        questions = {q: r for q, r in questions.items() if q[0] in args.dataset}
    if not questions or (args.action == "paired" and (args.dataset or not args.runs_root)):
        parser.error("Paired needs --runs-root and full manifest coverage; export must include a valid dataset.")
    routes, sources = posteriors(args.routes_root, frozen, manifest, questions, device=args.device)
    (export if args.action == "plan" else paired)(args, frozen, routes, sources, questions, manifest, commit)


if __name__ == "__main__":
    main()
