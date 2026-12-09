"""Export frozen plans from classifier-only results or score a complete fixed CUDA run."""
import argparse
import hashlib
import math
from collections import Counter
from pathlib import Path

from _common import ROOT
from _phase2 import sha256
from _phase5_analysis import Data, diagnostics, paired_bootstrap, summarize
from adaptive_rag_extension.cost_router import ARMS, CostRouter, calibrated, probabilities
from adaptive_rag_extension.io import index, read_json, read_lines, write_csv, write_json, write_rows
from colab_rosters import CONFIG, HISTORICAL, NEW
from colab_runs import digest_object, frozen_run, key

POLICY = ROOT / "configs/phase6_frozen_policy.json"


def frozen_inputs(policy, manifest):
    frozen = read_json(policy)
    if (frozen["schema"] != 1 or frozen["order"] != list(ARMS)
            or sha256(policy) != policy.with_suffix(".sha256").read_text().split()[0]
            or frozen["live_manifest_sha256"] != sha256(manifest)):
        raise ValueError("Frozen policy or Live roster has changed.")
    questions = index(read_json(manifest)["questions"], key)
    if Counter(q["observation"] for q in questions.values()) != {HISTORICAL: 200, NEW: 100}:
        raise ValueError("Unexpected 300-question observation roster.")
    return frozen, questions


def read_protocol(directory):
    protocol = read_json(directory / "protocol.json")
    signature = protocol.pop("sha256")
    if digest_object(protocol) != signature:
        raise ValueError(f"Edited protocol: {directory}")
    return protocol, signature


def posteriors(root, frozen, manifest_hash, questions, device=None):
    files = [root] if (root / "protocol.json").exists() else sorted({root / d / "routes" for d, _ in questions})
    routes = {}
    sources = []
    for folder in files:
        protocol, signature = read_protocol(folder)
        path = folder / "classifier_probabilities.jsonl"
        if (protocol["kind"] != "classifier" or protocol["adapter"] != frozen["classifier"]
                or protocol["selection"].get("manifest") != manifest_hash
                or (device is not None and protocol["device"] != device)):
            raise ValueError(f"Unverified classifier/manifest/device: {folder}")
        batch_rows = {}
        for batch_path in (folder / "batches").glob("*.json"):
            batch = read_json(batch_path)
            if batch["protocol_sha256"] != signature:
                raise ValueError(f"Mismatched classifier batch: {batch_path}")
            for row in batch["rows"]:
                if key(row) in batch_rows:
                    raise ValueError(f"Duplicate classifier batch row: {key(row)}")
                batch_rows[key(row)] = row
        exported = index(read_lines(path), key)
        if batch_rows != exported:
            raise ValueError(f"Classifier exports and completed batches differ: {folder}")
        for identity, row in exported.items():
            if row["device"] != protocol["device"] or identity in routes:
                raise ValueError(f"Duplicate or mismatched device for {identity}")
            raw = probabilities(row["probabilities"])
            baseline = ARMS[max(range(3), key=raw.__getitem__)]
            if row["argmax"] != baseline or any(not math.isclose(p, q, abs_tol=2e-6)
                                                 for p, q in zip(raw, calibrated(row["raw_logits"], 1))):
                raise ValueError(f"Invalid classifier probabilities or Argmax for {identity}")
            routes[identity] = {"raw": raw, "calibrated": calibrated(row["raw_logits"], frozen["temperature"]),
                                "argmax": baseline}
        sources.append({"classifier_protocol_sha256": signature, "posterior_sha256": sha256(path),
                        "device": protocol["device"], "n": len(exported)})
    if not questions.keys() <= routes.keys():
        raise ValueError("Missing classifier posteriors for one or more requested questions.")
    return routes, sources


def export_plans(args, frozen, questions):
    selected = {identity: q for identity, q in questions.items() if not args.dataset or identity[0] in args.dataset}
    if not selected:
        raise ValueError("No matching dataset requested.")
    manifest_hash = sha256(args.manifest)
    routes, sources = posteriors(args.routes_root, frozen, manifest_hash, selected, device=args.device)
    frozen_run(args.output, {"kind": "frozen_policy_plans", "policy_sha256": sha256(args.policy),
                             "manifest_sha256": manifest_hash, "classifier_sources": sources,
                             "question_count": len(selected), "datasets": sorted({d for d, _ in selected})})
    for name in ("raw_argmax", "balanced", "quality", "efficiency"):
        spec = frozen["policies"].get(name)
        router = None
        if spec and spec["kind"] != "raw_argmax":
            family = frozen["matrices"][spec["kind"]]
            loss = family[str(spec["shrinkage"])] if spec["kind"] == "shrinkage" else family
            router = CostRouter(loss, frozen["cost"], spec["lambda"])
        write_rows(args.output / f"{name}.jsonl",
                   ({"dataset": d, "question_id": qid,
                     "strategy": router.route(routes[d, qid]["raw"]).strategy if router else routes[d, qid]["argmax"]}
                    for d, qid in sorted(selected)))
    print(f"Exported four plans, each covering {len(selected)} questions.")


def paired_live(args, frozen, questions):
    manifest_hash = sha256(args.manifest)
    routes, sources = posteriors(args.routes_root, frozen, manifest_hash, questions, device="cuda")
    runs = {}
    protocols = {}
    for d in sorted({d for d, _ in questions}):
        folder = args.runs_root / d / "fixed"
        protocol, signature = read_protocol(folder)
        protocols[d] = signature
        if (protocol["kind"] != "live_bm25" or protocol["mode"] != "fixed" or protocol["device"] != "cuda"
                or protocol["manifest_sha256"] != manifest_hash):
            raise ValueError(f"Invalid fixed CUDA result protocol: {d}")
        for r in read_lines(folder / "results.jsonl"):
            q = d, r["qid"]
            token = q, r["selected_strategy"]
            if (q not in questions or token[1] not in tuple(ARMS) or token in runs or r["dataset"] != d
                    or r["mode"] != "fixed" or r["protocol_sha256"] != signature
                    or r["observation"] != questions[q]["observation"]
                    or hashlib.sha256(r["question"].encode()).hexdigest() != questions[q]["question_sha256"]
                    or r["status"] not in ("pass", "failed")
                    or (r["status"] == "failed" and (r["em"] != 0 or r["f1"] != 0))):
                raise ValueError(f"Unexpected or duplicate paired result {token}")
            runs[token] = {**r, "strategy_end_to_end_s": r.get("strategy_end_to_end_s", r["end_to_end_s"])}
    if set(runs) != {(q, a) for q in questions for a in ARMS}:
        raise ValueError(f"Expected all 900 terminal strategy attempts, found {len(runs)}.")
    rows = [{**entry, **routes[q], "strategies": {a: runs[q, a] for a in ARMS}} for q, entry in sorted(questions.items())]
    metrics, intervals = [], []
    for observation in (NEW, HISTORICAL):
        subset = [r for r in rows if r["observation"] == observation]
        data = Data(subset, live=True)
        decisions = diagnostics(data, frozen)
        group_metrics = [{"observation": observation, **r} for r in summarize(data, decisions)]
        write_csv(args.output / f"paired_metrics_{observation}.csv", group_metrics, lineterminator="\n")
        metrics.extend(group_metrics)
        intervals.extend({"observation": observation, **r} for r in paired_bootstrap(data, decisions))
    write_csv(args.output / "paired_metrics.csv", metrics, lineterminator="\n")
    write_csv(args.output / "paired_bootstrap.csv", intervals, lineterminator="\n")
    write_json(args.output / "paired_provenance.json",
               {"policy_sha256": sha256(args.policy), "manifest_sha256": manifest_hash,
                "fixed_cuda_protocols": protocols, "classifier_sources": sources,
                "questions": dict(Counter(r["observation"] for r in rows)),
                "terminal_failures": {o: {a: sum(r["observation"] == o and r["strategies"][a]["status"] == "failed"
                                                for r in rows) for a in ARMS} for o in (NEW, HISTORICAL)},
                "latency_kind": "reused_warm_strategy_latency_excludes_classification",
                "step_metric": "actual_BM25_retrieval_calls_in_terminal_attempt",
                "zero_quality_on_failed_attempt": True})
    print("Scored 300 paired CUDA questions, reported separately by observation history.")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("plan", "paired"))
    p.add_argument("--manifest", type=Path, default=CONFIG / "live_test_manifest.json")
    p.add_argument("--policy", type=Path, default=POLICY)
    p.add_argument("--routes-root", type=Path, required=True)
    p.add_argument("--runs-root", type=Path)
    p.add_argument("--dataset", action="append", help="When planning, restrict to these datasets.")
    p.add_argument("--device", choices=("mps", "cuda", "cpu"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    frozen, questions = frozen_inputs(args.policy, args.manifest)
    if args.action == "plan":
        export_plans(args, frozen, questions)
    elif args.runs_root and not args.dataset and args.device in (None, "cuda"):
        paired_live(args, frozen, questions)
    else:
        p.error("Paired replay requires --runs-root, a CUDA classifier, and the full manifest.")


if __name__ == "__main__":
    main()
