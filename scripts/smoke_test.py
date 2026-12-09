#!/usr/bin/env python3
"""Run live A/B/C on the pinned official MuSiQue test subset."""
import argparse
import csv
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
from time import perf_counter
from unittest.mock import patch

import requests

from _local_m3 import MODELS, flush_json, now
from _phase2 import (
    CORPUS_COUNT, ES_URL, LLM_URL, RETRIEVER_URL, ROOT, STRATEGIES, UPSTREAM_SHA, WORK,
    expose_upstream, prompt_set_one, read_jsonl, upstream_path,
)
from adaptive_rag_extension.metrics import score
from adaptive_rag_extension.replay import musique_aliases

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("NLTK_DATA", str(WORK / "nltk"))

SUMMARY_FIELDS = (
    "qid", "question", "gold_answer", "generated_answer", "selected_strategy", "status",
    "classifier_probabilities", "classification_s", "retrieval_steps", "llm_calls", "official_step",
    "input_tokens", "output_tokens", "retrieval_s", "generation_s", "end_to_end_s",
    "peak_mps_live_bytes", "peak_mps_driver_bytes", "peak_process_rss_bytes", "device",
    "cpu_fallback", "em", "f1", "error",
)


def text_digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


class LiveTransport:
    def __init__(self):
        self.http = requests.Session()
        self.http.trust_env = False
        self.events = []

    def retrieve(self, url, params):
        if url.rstrip("/") != RETRIEVER_URL + "/retrieve":
            raise ValueError("Unexpected retriever endpoint.")
        start = perf_counter()
        response = self.http.post(RETRIEVER_URL + "/retrieve/", json=params, timeout=60)
        response.raise_for_status()
        result = response.json()
        documents = [
            {"id": hit["id"], "title": hit["title"], "score": hit["score"],
             "paragraph_sha256": text_digest(hit["paragraph_text"])}
            for hit in result["retrieval"]
        ]
        self.events.append({
            "kind": "retrieval", "query": params["query_text"], "request": params.copy(),
            "documents": documents, "service_s": result["retrieval_time_s"],
            "wall_s": perf_counter() - start,
        })
        return response

    def generate(self, **params):
        if params.pop("model_name") != MODELS["flan-t5-xl"][0]:
            raise ValueError("Unexpected model requested by upstream.")
        start = perf_counter()
        try:
            response = self.http.get(LLM_URL + "/generate/", params=params, timeout=900)
        except requests.RequestException as error:
            self.events.append({
                "kind": "generation_error", "exception": type(error).__name__,
                "prompt_sha256": text_digest(params["prompt"]), "wall_s": perf_counter() - start,
            })
            raise RuntimeError(f"Local LLM transport failed: {type(error).__name__}") from None
        if not response.ok:
            self.events.append({
                "kind": "generation_error", "status_code": response.status_code,
                "detail": response.text, "prompt_sha256": text_digest(params["prompt"]),
                "wall_s": perf_counter() - start,
            })
            raise RuntimeError(f"LLM HTTP {response.status_code}: {response.text}")
        result = response.json()
        if result["device"] != "mps:0" or result["cpu_fallback"] != "disabled":
            raise RuntimeError("Unexpected generator device or CPU fallback setting.")
        request = {key: value for key, value in params.items() if key != "prompt"}
        self.events.append({
            "kind": "generation", "prompt_sha256": text_digest(params["prompt"]),
            "request": request, "service_s": result["run_time_in_seconds"],
            "wall_s": perf_counter() - start, **result,
        })
        return result


@lru_cache
def pinned_tokenizer(model_name):
    from transformers import AutoTokenizer

    repo, revision = MODELS["flan-t5-xl"]
    if model_name != repo:
        raise ValueError(f"Unconfigured local tokenizer: {model_name}")
    return AutoTokenizer.from_pretrained(repo, revision=revision, local_files_only=True, token=False)


def load_upstream(upstream, transport):
    import diskcache

    expose_upstream(upstream)
    real_cache = diskcache.Cache
    # Scope legacy import-time caches to the phase2 workspace. All live calls use the traced transports.
    with patch.object(diskcache, "Cache", side_effect=lambda path: real_cache(
        WORK / "upstream_cache" / Path(path).name
    )):
        from commaqa.inference import configurable_inference, ircot, prompt_reader
        from commaqa.models import llm_client_generator

    original_exit = ircot.StepByStepExitControllerParticipant.query

    def traced_exit(participant, state, debug=False):
        next_state = original_exit(participant, state, debug=debug)
        sentences = state.data[participant.generation_key]
        continued = next_state.next == participant.next_model
        if continued:
            reason = "continue"
        elif sentences and participant.answer_extractor_regex.match(sentences[-1]):
            reason = "answer_pattern"
        elif sentences and not sentences[-1]:
            reason = "empty_sentence"
        else:
            reason = "sentence_limit"
        usable = ircot.remove_reasoning_sentences(sentences)
        query_basis = usable[-1].strip() if usable and usable[-1].strip() else state.data["question"]
        transport.events.append({
            "kind": "ircot_exit", "reason": reason, "latest_sentence": sentences[-1] if sentences else None,
            "sentence_count": len(sentences),
            "next_expected_query": ircot.remove_wh_words(query_basis) if continued else None,
        })
        return next_state

    ircot.StepByStepExitControllerParticipant.query = traced_exit
    ircot.safe_post_request = transport.retrieve
    llm_client_generator.llm_call = transport.generate
    prompt_reader.get_tokenizer = pinned_tokenizer
    return configurable_inference, ircot.remove_wh_words


def config(upstream, strategy, limit, dataset="musique"):
    import _jsonnet

    path = upstream / "base_configs" / f"{STRATEGIES[strategy]}_flan_t5_xl_{dataset}.jsonnet"
    content = path.read_text()
    values = {"valid_qids": prompt_set_one(upstream, dataset)}
    if strategy != "A":
        values.update(bm25_retrieval_count=15 if strategy == "B" else 6, distractor_count="1")
    for name, value in values.items():
        content, count = re.subn(
            rf"(?ms)^(local {name}\s*=\s*).*?;",
            lambda match: match[1] + json.dumps(value) + ";", content,
        )
        if count != 1:
            raise ValueError(f"Expected one declaration for {name} in {path.name}")
    rendered = json.loads(_jsonnet.evaluate_snippet(path.name, content, ext_vars={
        "RETRIEVER_HOST": "http://127.0.0.1", "RETRIEVER_PORT": "8000",
    }))
    rendered["reader"].update(add_paras=False, add_gold_paras=False, add_pinned_paras=False)
    for participant in rendered["models"].values():
        if "prompt_file" in participant:
            participant["prompt_file"] = str(upstream / participant["prompt_file"])
        if "model_tokens_limit" in participant:
            participant["model_tokens_limit"] = limit
    return rendered


def select_questions(official_test, qids, count):
    by_id = {row["question_id"]: row for row in read_jsonl(official_test)}
    if qids:
        if len(qids) != len(set(qids)):
            raise ValueError("Duplicate --qid values.")
        return [by_id[qid] for qid in qids]
    buckets = [[row for qid, row in by_id.items() if qid.startswith(f"{hops}hop")] for hops in (2, 3, 4)]
    chosen = []
    while len(chosen) < count:
        for bucket in buckets:
            if bucket and len(chosen) < count:
                chosen.append(bucket.pop(0))
    return chosen


def max_metric(calls, key):
    return max((call["sampled_peak_memory"][key] for call in calls if key in call["sampled_peak_memory"]),
               default=None)


def run_question(strategy, row, example, decomposer, config_map, transport, upstream, aliases, normalize_query,
                 *, dataset="musique", references=None):
    transport.events.clear()
    if references is None:
        references = musique_aliases(row, aliases) if dataset == "musique" else row["answers_objects"][0]["spans"]
    result = {
        "qid": row["question_id"], "question": row["question_text"],
        "gold_answer": row["answers_objects"][0]["spans"][0],
        "gold_aliases": references, "selected_strategy": strategy,
        "upstream_strategy": STRATEGIES[strategy], "classifier_probabilities": None,
        "classification_s": None, "selection_mode": "forced", "started_at": now(),
    }
    answer = None
    chain = ""
    start = perf_counter()
    try:
        if example["paras"] or example["titles"]:
            raise ValueError("The inference reader must supply an empty document list.")
        _, answer, chain = decomposer.return_qid_prediction(
            example, override_answer_by=config_map.get("override_answer_by"), silent=True
        )
        if not answer:
            raise ValueError("The upstream decomposer returned an empty answer.")
        result["status"] = "pass"
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}")
    result["end_to_end_s"] = perf_counter() - start
    events = list(transport.events)
    searches = [event for event in events if event["kind"] == "retrieval"]
    calls = [event for event in events if event["kind"] == "generation"]
    queries = [event["query"] for event in searches]
    exits = [event for event in events if event["kind"] == "ircot_exit"]
    expected_followups = [event["next_expected_query"] for event in exits if event["next_expected_query"]]
    followups_match = queries[1:] == expected_followups if strategy == "C" else None
    steps = {"A": 0, "B": 1, "C": 1 + chain.count("Exit? No.")}[strategy] if result["status"] == "pass" else None
    if result["status"] == "pass":
        expected = {"A": 0, "B": 1}.get(strategy)
        if (expected is not None and len(searches) != expected) or (
            strategy == "C" and not 1 <= len(searches) <= 10
        ) or (expected is not None and len(calls) != 1):
            result.update(status="failed", error="Unexpected number of live retrieval or generation calls.")
        if queries and queries[0] != normalize_query(row["question_text"]):
            result.update(status="failed", error="Initial BM25 query differs from upstream normalization.")
        if searches and not searches[0]["documents"]:
            result.update(status="failed", error="Initial BM25 query returned zero documents.")
        if strategy == "C" and (not exits or not followups_match or len(calls) != len(exits) + 1):
            result.update(status="failed", error="IRCoT retrieval or completion did not follow the upstream state trace.")
        if result["status"] == "pass":
            values = score(answer, result["gold_aliases"], dataset, upstream)
            result.update(em=values["exact_match"], f1=values["f1"])
    result.update(
        generated_answer=answer if calls else None, retrieval_queries=queries, retrieval_steps=len(searches),
        llm_calls=len(calls), official_step=steps,
        ircot_distinct_followup=bool(queries and any(q != queries[0] for q in queries[1:])),
        ircot_queries_match_reasoning=followups_match,
        ircot_termination=exits[-1]["reason"] if exits else None,
        input_tokens=sum(call["input_tokens"] for call in calls),
        output_tokens=sum(call["output_tokens"] for call in calls),
        retrieval_s=sum(search["service_s"] for search in searches),
        generation_s=sum(call["service_s"] for call in calls),
        peak_mps_live_bytes=max_metric(calls, "mps_live_bytes"),
        peak_mps_driver_bytes=max_metric(calls, "mps_driver_bytes"),
        peak_process_rss_bytes=max_metric(calls, "rss_bytes"),
        device=calls[0]["device"] if calls else None,
        cpu_fallback=calls[0]["cpu_fallback"] if calls else None,
        retrieved_documents=[search["documents"] for search in searches],
        official_chain=[line if len(line) <= 1000 else {"sha256": text_digest(line), "chars": len(line)}
                        for line in chain.splitlines()],
        events=events,
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--questions", type=int, choices=(3, 10), default=3)
    parser.add_argument("--qid", action="append", help="Explicit official test QID for a diagnostic run.")
    parser.add_argument("--prompt-budget", type=int, default=6000,
                        help="Upstream prompt+completion budget. Record any hardware-specific change.")
    parser.add_argument("--output", type=Path, default=ROOT / "results/phase2/reproduced")
    args = parser.parse_args()
    if not 200 < args.prompt_budget <= 6000:
        parser.error("prompt budget must be in 201–6000")
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    for name in ("smoke_test.jsonl", "smoke_test_summary.csv"):
        if (output / name).exists():
            parser.error(f"{output / name} already exists. Use a new output directory.")

    upstream = upstream_path()
    transport = LiveTransport()
    official_test = WORK / "processed_data/musique/test_subsampled.jsonl"
    questions = select_questions(official_test, args.qid, args.questions)
    aliases = json.loads((upstream / "official_evaluation/musique/.answer_aliases.json").read_text())
    runner, normalize_query = load_upstream(upstream, transport)
    if transport.http.get(ES_URL + "/musique/_count", timeout=20).json()["count"] != CORPUS_COUNT:
        raise RuntimeError("Full official MuSiQue BM25 index is required.")
    metadata = {
        "started_at": now(), "upstream": UPSTREAM_SHA, "generator": MODELS["flan-t5-xl"],
        "dataset_provenance": json.loads((WORK / "musique_provenance.json").read_text()),
        "selected_qids": [r["question_id"] for r in questions],
        "selection": "first official test row from each hop count in 2 / 3 / 4 order" if not args.qid else "explicit QIDs",
        "prompt_set": 1, "prompt_budget": args.prompt_budget,
        "retriever": transport.http.get(RETRIEVER_URL + "/", timeout=30).json(),
        "llm": transport.http.get(LLM_URL + "/", timeout=30).json(),
    }
    transport.retrieve(RETRIEVER_URL + "/retrieve/", {
        "query_text": "Atlantic Ocean coastal towns", "retrieval_method": "retrieve_from_elasticsearch",
        "corpus_name": "musique", "document_type": "title_paragraph_text", "max_hits_count": 3,
    })
    transport.generate(model_name=MODELS["flan-t5-xl"][0], prompt="What is the capital of France?", max_length=8)
    metadata["warmup"] = list(transport.events)
    flush_json(output / "smoke_test_run.json", metadata)

    roster_path = WORK / "live_roster.jsonl"
    roster_path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in questions))
    results = []
    with (output / "smoke_test.jsonl").open("x", encoding="utf-8") as raw, (
        output / "smoke_test_summary.csv"
    ).open("x", newline="", encoding="utf-8") as csv_handle:
        writer = csv.DictWriter(csv_handle, SUMMARY_FIELDS, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        for strategy in STRATEGIES:
            settings = config(upstream, strategy, args.prompt_budget)
            reader = runner.load_reader(None, settings)
            decomposer, _ = runner.build_decomposer_and_models(settings)
            examples = list(reader.read_examples(roster_path))
            if [example["qid"] for example in examples] != metadata["selected_qids"]:
                raise ValueError("The upstream reader changed the selected roster.")
            for question, example in zip(questions, examples, strict=True):
                print(f"Running {strategy} on {question['question_id']}", flush=True)
                result = run_question(strategy, question, example, decomposer, settings, transport,
                                      upstream, aliases, normalize_query)
                results.append(result)
                raw.write(json.dumps(result, ensure_ascii=False, allow_nan=False) + "\n")
                raw.flush()
                writer.writerow(result)
                csv_handle.flush()
                print(result["status"], result["generated_answer"], result["retrieval_steps"],
                      result.get("error", ""), flush=True)
    metadata.update(
        finished_at=now(), completed_rows=len(results), passed_rows=sum(r["status"] == "pass" for r in results),
        distinct_ircot_rows=sum(r["selected_strategy"] == "C" and r["ircot_distinct_followup"] for r in results),
    )
    flush_json(output / "smoke_test_run.json", metadata)
    if metadata["passed_rows"] != len(results) or not metadata["distinct_ircot_rows"]:
        raise SystemExit("One or more live checks require investigation. See the recorded runs.")


if __name__ == "__main__":
    main()
