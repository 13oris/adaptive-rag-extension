"""Resumable live benchmark and live QA inference on explicit backends."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from statistics import fmean, median
import tempfile
from time import perf_counter

from _common import ROOT
from _local_m3 import MODELS, now
from _phase2 import RETRIEVER_URL, read_jsonl, sha256, upstream_path
from adaptive_rag_extension.io import write_json, write_rows
from colab_rosters import CONFIG, PHASE4, official, source_rows, text_hash

BUDGET = 6000
CLASSIFIER_REPORT = ROOT / "results/phase3/training/run.json"
PHASE3_ADAPTER_CONFIG_SHA256 = "a8d1157866aadd5c07ed3c0f7e326961655826d1d804384a5d056c43109b1fd2"


def key(row):
    return row["dataset"], row["question_id"]


def read_json(path):
    return json.loads(path.read_text())


def digest_object(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def verify_adapter(adapter):
    manifest = read_json(CLASSIFIER_REPORT)
    if sha256(adapter / "adapter_model.safetensors") != manifest["best_adapter_sha256"]:
        raise ValueError("The adapter does not match the selected Phase 3 checkpoint.")
    config_hash = sha256(adapter / "adapter_config.json")
    if config_hash != PHASE3_ADAPTER_CONFIG_SHA256:
        raise ValueError("The saved PEFT configuration differs from Phase 3.")
    return {"weights_sha256": manifest["best_adapter_sha256"], "config_sha256": config_hash,
            "base_revision": MODELS["t5-large"][1]}


def backend_identity(device):
    import torch
    import transformers

    return {"torch": torch.__version__, "transformers": transformers.__version__,
            "cuda_build": torch.version.cuda if device == "cuda" else None,
            "gpu": torch.cuda.get_device_name() if device == "cuda" else None}


def frozen_run(out, specification):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "protocol.json"
    signature = digest_object(specification)
    if path.exists():
        if read_json(path) != {"sha256": signature, **specification}:
            raise ValueError("Result directory already belongs to a different protocol.")
    else:
        write_json(path, {"sha256": signature, **specification})
    return signature


def load_routes(items, adapter, training, device, batch, out, selection):
    from _colab_models import classify, load

    import torch

    normalized_items = [{"dataset": r["dataset"], "question_id": r["question_id"],
                         "question": r["question"] if "question" in r else r["question_text"]} for r in items]
    opts = {"kind": "classifier", "adapter": training, "device": device, "batch_size": batch, "runtime": backend_identity(device),
            "selection": selection, "question_digest": digest_object(normalized_items)}
    signature = frozen_run(out, opts)
    known = {}
    for path in (out / "batches").glob("*.json"):
        record = read_json(path)
        if record["protocol_sha256"] != signature:
            raise ValueError("Saved classifier batch differs from this protocol.")
        for row in record["rows"]:
            if key(row) in known:
                raise ValueError(f"Duplicate classifier row {key(row)}.")
            known[key(row)] = row
    pending = [item for item in normalized_items if key(item) not in known]
    if pending:
        model, tokenizer, loaded = load("t5-large", device, adapter=adapter)
        warmup = next(classify(model, tokenizer, device, [{"dataset":"probe", "question_id":"warmup",
                       "question":"What is the capital of France?"}], 1))
        started = now()
        try:
            for offset in range(0, len(pending), batch):
                sample = pending[offset:offset+batch]
                rows = list(classify(model, tokenizer, device, sample, batch))
                write_json(out / "batches" / (digest_object([key(r) for r in rows]) + ".json"),
                           {"protocol_sha256": signature, "rows": rows})
                known.update((key(r), r) for r in rows)
                if offset % (batch * 20) == 0:
                    print(f"classified {len(known)}/{len(items)}", flush=True)
        finally:
            write_json(out / "sessions" / (started.replace(":", "-") + ".json"),
                       {"loaded": loaded, "warmup": warmup, "started": started, "finished": now()})
            del model
            if device == "cuda":
                torch.cuda.empty_cache()
            if device == "mps":
                torch.mps.empty_cache()
    if set(known) != {key(r) for r in items}:
        raise ValueError("Saved classifier inputs differ from the roster.")
    write_rows(out / "classifier_probabilities.jsonl", (known[key(r)] for r in items))
    return known


def cohort(args, upstream):
    locked = read_json(args.manifest)
    entries = [r for r in locked["questions"] if r["dataset"] == args.dataset]
    archives = official(upstream)
    mats = {"released_test": upstream / "processed_data.tar.gz",
            "musique_raw_dev": args.musique, "2wiki_raw_dev": args.two_wiki}
    selected = {}
    for source in sorted({r["source"] for r in entries}):
        path = mats[source]
        if path is None or sha256(path) != locked["source_sha256"][source]:
            raise ValueError(f"Missing or modified source: {source}")
        needed = {r["question_id"] for r in entries if r["source"] == source}
        for row in source_rows(source, args.dataset, archives, args.musique, args.two_wiki):
            qid = row["question_id"]
            if qid in needed:
                selected[qid] = row
    out = []
    for entry in entries:
        row = selected[entry["question_id"]]
        if text_hash(row) != entry["question_sha256"]:
            raise ValueError(f"Frozen QA text changed for {entry['question_id']}.")
        # Dataset and provenance travel with the question, never into the generator prompt.
        out.append({**row, "dataset": args.dataset, "observation": entry["observation"], "stratum": entry["stratum"]})
    if not out:
        raise ValueError("Selected dataset has no locked questions.")
    return out


class Response:
    ok = True

    def __init__(self, retrieval, seconds):
        self.data = {"retrieval": retrieval, "time_in_seconds": round(seconds, 1), "retrieval_time_s": seconds}

    def json(self):
        return self.data


class Transport:
    def __init__(self, retriever, model, tokenizer, device):
        self.retriever, self.model, self.tokenizer, self.device = retriever, model, tokenizer, device
        self.events = []

    def retrieve(self, url, params):
        if url.rstrip("/") != RETRIEVER_URL + "/retrieve":
            raise ValueError("Unexpected retrieval endpoint.")
        p = params.copy()
        if p.pop("retrieval_method", None) != "retrieve_from_elasticsearch":
            raise ValueError("Only real Elasticsearch BM25 is supported.")
        start = perf_counter()
        try:
            hits = self.retriever.retrieve_from_elasticsearch(**p)
        except Exception as error:
            self.events.append({"kind": "retrieval_error", "error": str(error), "wall_s": perf_counter()-start})
            raise
        sec = perf_counter() - start
        docs = [{"id": h["id"], "title": h["title"], "score": h["score"],
                 "paragraph_sha256": hashlib.sha256(h["paragraph_text"].encode()).hexdigest()} for h in hits]
        self.events.append({"kind": "retrieval", "query": p["query_text"], "documents": docs,
                            "service_s": sec, "wall_s": sec, "request": p})
        return Response(hits, sec)

    def generate(self, **params):
        from _colab_models import generate

        if params.pop("model_name") != MODELS["flan-t5-xl"][0]:
            raise ValueError("Unexpected model.")
        start = perf_counter()
        prompt_hash = hashlib.sha256(params["prompt"].encode()).hexdigest()
        try:
            result = generate(self.model, self.tokenizer, self.device, **params)
        except Exception as error:
            self.events.append({"kind": "generation_error", "error": str(error), "prompt_sha256": prompt_hash,
                                "wall_s": perf_counter()-start})
            raise
        self.events.append({"kind": "generation", "prompt_sha256": prompt_hash, "wall_s": perf_counter()-start,
                            "service_s": result["run_time_in_seconds"], **result})
        return result


def live(args, upstream, items):
    from _colab_models import load
    from colab_retrieval import DATASET_CORPUS, cluster, index_info, retriever
    from prepare_evaluation_gold import two_wiki
    from smoke_test import config, load_upstream, run_question

    es = cluster()
    origin = index_info(es, DATASET_CORPUS[args.dataset])
    # Compare content protocol rather than a transient UUID, so a verified restore can resume.
    index_contract = {k: origin[k] for k in ("corpus", "count", "metadata", "primary_shards", "elasticsearch", "lucene")}
    routes = read_jsonl(args.routes / "classifier_probabilities.jsonl") if args.routes else ()
    routes = {key(r): r for r in routes}
    timed_classification = args.mode == "argmax" or (args.mode == "policy" and args.routes is not None)
    if timed_classification:
        if not {key(r) for r in items}.issubset(routes):
            raise ValueError("Run the separate classifier pass first.")
        if any(routes[key(r)]["classification_s"] is None for r in items):
            raise ValueError("Use a batch-size-1 classification pass for routed timing.")
    selected_policy = {}
    if args.mode == "policy":
        for r in read_jsonl(args.policy_plan):
            if r["dataset"] != args.dataset:
                continue
            if r["strategy"] not in "ABC" or len(r["strategy"]) != 1 or key(r) in selected_policy:
                raise ValueError("Invalid or duplicate frozen policy selection.")
            selected_policy[key(r)] = r["strategy"]
        if not {key(r) for r in items}.issubset(selected_policy):
            raise ValueError("Policy selections are missing for one or more locked questions.")
    lock = {"kind": "live_bm25", "git_revision": args.revision, "manifest_sha256": sha256(args.manifest),
            "runtime": backend_identity(args.device),
            "device": args.device, "attention": args.attention, "budget": BUDGET,
            "generation_revision": MODELS["flan-t5-xl"][1], "index": index_contract, "mode": args.mode,
            "routes_sha256": sha256(args.routes / "protocol.json") if args.routes else None,
            "max_attempts": args.max_attempts}
    if args.mode == "policy":
        lock["policy_plan_sha256"] = sha256(args.policy_plan)
        if args.routes:
            lock["classifier_posteriors_sha256"] = sha256(args.routes / "classifier_probabilities.jsonl")
    signature = frozen_run(args.output, lock)
    if args.mode == "fixed":
        plan = [(row, arm) for row in items for arm in "ABC"]
    else:
        plan = [(row, routes[key(row)]["argmax"] if args.mode == "argmax" else selected_policy[key(row)]) for row in items]
    planned = {(row["question_id"], arm) for row, arm in plan}
    saved_results = args.output / "results.jsonl"
    if saved_results.exists() and any((r["qid"], r["selected_strategy"]) not in planned for r in read_jsonl(saved_results)):
        raise ValueError("Resume with at least the already measured roster size.")
    pending, complete = [], []
    for row, arm in plan:
        qid = row["question_id"]
        folder = args.output / "questions" / digest_object([args.dataset, qid, arm])[:32]
        attempts = [read_json(p) for p in sorted(folder.glob("attempt-*.json"))]
        if any(a["protocol_sha256"] != signature or a["qid"] != qid or a["selected_strategy"] != arm for a in attempts):
            raise ValueError("Saved attempt has a different protocol or identity.")
        if attempts and (attempts[-1]["status"] == "pass" or len(attempts) >= args.max_attempts):
            complete.append(attempts[-1])
        else:
            pending.append((row, arm, folder, len(attempts)))
    print(f"completed {len(complete)}/{len(plan)}; pending {len(pending)}", flush=True)
    if not pending:
        write_rows(args.output / "results.jsonl", complete)
        return
    model, tokenizer, loaded = load("flan-t5-xl", args.device, attention=args.attention)
    transport = Transport(retriever(es, upstream), model, tokenizer, args.device)
    runner, normalize = load_upstream(upstream, transport)
    alias = read_json(upstream / "official_evaluation/musique/.answer_aliases.json") if args.dataset == "musique" else {}
    golds = {}
    if args.dataset == "2wikimultihopqa":
        if args.two_wiki is None:
            raise ValueError("Official 2Wiki raw aliases archive is required.")
        golds = two_wiki(args.two_wiki, {r["question_id"] for r in items})
    warmup = transport.generate(model_name=MODELS["flan-t5-xl"][0], prompt="What is the capital of France?", max_length=8)
    started = now()
    metadata = {"protocol_sha256": signature, "started": started, "loaded": loaded, "warmup": warmup, "index": origin}
    session = args.output / "sessions" / (started.replace(":", "-") + ".json")
    write_json(session, metadata)
    with tempfile.TemporaryDirectory() as temp:
        roster = Path(temp) / "roster.jsonl"
        # Gold context is retained only for metric aliases outside the decoder.
        write_rows(roster, ({**row, "contexts": []} for row in items))
        configs = {}
        try:
            for row, arm, folder, prev in pending:
                if arm not in configs:
                    cfg = config(upstream, arm, BUDGET, args.dataset)
                    reader = runner.load_reader(None, cfg)
                    examples = {x["qid"]: x for x in reader.read_examples(roster)}
                    decomposer, _ = runner.build_decomposer_and_models(cfg)
                    configs[arm] = (cfg, examples, decomposer)
                cfg, examples, decomposer = configs[arm]
                qid = row["question_id"]
                for attempt in range(prev+1, args.max_attempts+1):
                    event = run_question(arm, row, deepcopy(examples[qid]), decomposer, cfg, transport, upstream,
                                         alias, normalize, dataset=args.dataset, references=golds.get(qid))
                    route = routes.get(key(row))
                    event.update(dataset=args.dataset, observation=row["observation"], stratum=row["stratum"],
                                 protocol_sha256=signature, mode=args.mode, index_uuid=origin["uuid"], attempt=attempt,
                                 finished_at=now(), classifier=route)
                    event["strategy_end_to_end_s"] = event["end_to_end_s"]
                    if timed_classification:
                        event["end_to_end_s"] += route["classification_s"]
                        event["latency_kind"] = "sum_of_separately_timed_classification_and_live_strategy"
                    if event["status"] != "pass":
                        event.update(em=0.0, f1=0.0)
                    write_json(folder / f"attempt-{attempt:03}.json", event)
                    print(args.dataset, qid, arm, event["status"], round(event["end_to_end_s"], 3), attempt, flush=True)
                    if event["status"] == "pass":
                        break
                    if args.device == "cuda":
                        from torch import cuda
                        cuda.empty_cache()
                complete.append(event)
                if len(complete) % 5 == 0 or len(complete) == len(plan):
                    write_rows(args.output / "results.jsonl", complete)
        finally:
            write_json(session, {**metadata, "finished": now(), "terminal_rows": len(complete)})


def report(args):
    data = list(read_jsonl(args.output / "results.jsonl"))
    if any(r["dataset"] != args.dataset for r in data):
        raise ValueError("Wrong dataset in the results.")
    protocol = read_json(args.output / "protocol.json")
    if protocol["device"] != args.device or protocol["mode"] != args.mode:
        raise ValueError("The requested summary device or mode differs from the locked run.")
    sessions = [read_json(p) for p in sorted((args.output / "sessions").glob("*.json"))]
    result = {"planned_questions": args.count, "rows": len(data), "modes": {},
              "device": protocol["device"], "attention": protocol["attention"],
              "generator_sessions": [v["loaded"] for v in sessions],
              "clock": ("sum of separately timed batch-one classification and live warm strategy"
                        if args.mode == "argmax" or (args.mode == "policy" and protocol.get("routes_sha256"))
                        else "warm strategy wall incl local search and decoding")}
    from _phase2 import read_jsonl as read_mps
    reference = ({(r["qid"], r["selected_strategy"]): r for r in read_mps(PHASE4 / "dev_strategy_results.jsonl")
                  if r["phase4_mode"].startswith("fixed_")} if args.benchmark else {})
    for arm in "ABC":
        rows = [r for r in data if r["selected_strategy"] == arm]
        if not rows:
            continue
        pass_rows = [r for r in rows if r["status"] == "pass"]
        result["modes"][arm] = m = {"n": len(rows), "pass": len(pass_rows),
                                   **{metric: fmean(r[metric] for r in rows) for metric in
                                      ("em", "f1", "retrieval_steps", "input_tokens", "output_tokens", "llm_calls", "retrieval_s", "generation_s")},
                                   "avg_s": fmean(r["end_to_end_s"] for r in rows),
                                   "median_s": median(r["end_to_end_s"] for r in rows),
                                   "peak_cuda_allocated_bytes": max((g["sampled_peak_memory"]["cuda_peak_allocated_bytes"]
                                       for r in rows for g in r["events"] if g["kind"] == "generation" and
                                       "cuda_peak_allocated_bytes" in g["sampled_peak_memory"]), default=None),
                                   "peak_cuda_reserved_bytes": max((g["sampled_peak_memory"]["cuda_peak_reserved_bytes"]
                                       for r in rows for g in r["events"] if g["kind"] == "generation" and
                                       "cuda_peak_reserved_bytes" in g["sampled_peak_memory"]), default=None)}
        m["decoder_tokens_per_generation_s"] = (sum(r["output_tokens"] for r in pass_rows) /
                                                sum(r["generation_s"] for r in pass_rows)) if pass_rows else None
        if args.benchmark:
            paired = [(r,reference[r["qid"],arm]) for r in pass_rows if (r["qid"],arm) in reference]
            m["mps_matched_rows"] = len(paired)
            if paired and args.device == "cuda":
                m["mps_over_cuda_speedup"] = sum(b["end_to_end_s"] for _,b in paired) / sum(a["end_to_end_s"] for a,_ in paired)
                m["mps_em"] = fmean(b["em"] for _,b in paired)
                m["mps_f1"] = fmean(b["f1"] for _,b in paired)
                m["exact_answer_agreement"] = sum(a["generated_answer"]==b["generated_answer"] for a,b in paired)
                m["mps_mean_s"] = fmean(b["end_to_end_s"] for _,b in paired)
    if (args.benchmark and args.device == "cuda" and len(result["modes"]) == 3
            and all(m["pass"] == m["n"] == 10 for m in result["modes"].values())):
        hours = 300*sum(m["avg_s"] for m in result["modes"].values())/3600
        result["extrapolated_model_and_search_hours_for_300"] = hours
        result["compute_units_scenario_only"] = (hours * args.cu_per_hour if args.cu_per_hour is not None else None)
    result["by_observation"] = {kind: {"runs": len(rows), "passes": sum(r["status"]=="pass" for r in rows),
        "em": fmean(r["em"] for r in rows), "f1": fmean(r["f1"] for r in rows)}
        for kind in sorted({r["observation"] for r in data}) for rows in [[r for r in data if r["observation"]==kind]]}
    if args.mode == "fixed" and args.routes:
        routes = {key(r):r for r in read_jsonl(args.routes / "classifier_probabilities.jsonl")}
        reused = [r for r in data if r["selected_strategy"] == routes[r["dataset"],r["qid"]]["argmax"]]
        result["reused_argmax"] = {"n": len(reused), "em": fmean(r["em"] for r in reused),
                                    "f1": fmean(r["f1"] for r in reused), "end_to_end_latency": None}
    if args.routes:
        qids = {r["qid"] for r in data}
        used = [r for r in read_jsonl(args.routes / "classifier_probabilities.jsonl") if r["question_id"] in qids]
        times = [r["classification_s"] for r in used if r["classification_s"] is not None]
        route_sessions = [read_json(p) for p in sorted((args.routes / "sessions").glob("*.json"))]
        result["classifier"] = {"load_and_memory": [r["loaded"] for r in route_sessions],
                                "mean_per_question_s": fmean(times) if times else None}
    write_json(args.output / "summary.json", result)
    print(json.dumps(result, indent=2))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("classify", "live", "summary"))
    p.add_argument("--manifest", type=Path, default=CONFIG / "live_test_manifest.json")
    p.add_argument("--dataset", required=True)
    p.add_argument("--count", type=int, default=50)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--routes", type=Path)
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--attention", choices=("original", "blocked"))
    p.add_argument("--musique", type=Path)
    p.add_argument("--two-wiki", type=Path)
    p.add_argument("--adapter", type=Path)
    p.add_argument("--revision", help="Exact extension checkout SHA, as logged in Notebook 01.")
    p.add_argument("--mode", choices=("fixed", "argmax", "policy"), default="fixed")
    p.add_argument("--policy-plan", type=Path, help="Frozen Phase 5 selections as dataset, question_id, strategy JSONL.")
    p.add_argument("--max-attempts", type=int, default=2)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--cu-per-hour", type=float)
    args = p.parse_args()
    args.attention = args.attention or ("blocked" if args.device == "mps" else "original")
    if not 1 <= args.max_attempts <= 5 or not 1 <= args.count <= 50:
        p.error("Count must be 1–50 and max-attempts 1–5.")
    if args.mode == "policy" and args.action == "live" and args.policy_plan is None:
        p.error("--mode policy needs --policy-plan.")
    if args.cu_per_hour is not None and args.cu_per_hour < 0:
        p.error("Compute units per hour must be nonnegative.")
    if args.action == "summary":
        report(args)
        return
    upstream = upstream_path()
    items = cohort(args, upstream)[:args.count]
    if args.action == "classify":
        if args.adapter is None:
            p.error("--adapter required.")
        load_routes(items, args.adapter, verify_adapter(args.adapter), args.device, 1,
                    args.output, {"manifest": sha256(args.manifest)})
    else:
        if args.revision is None:
            p.error("--revision required.")
        live(args, upstream, items)


if __name__ == "__main__":
    main()
