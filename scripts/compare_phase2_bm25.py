#!/usr/bin/env python3
"""Compare the original 7.10.2 BM25 results with live Phase 2 ES 8 results."""
import argparse
from itertools import islice
import json
import os
from pathlib import Path

import requests

from _local_m3 import flush_json, now
from _phase2 import CORPUS_COUNT, ES_URL, ES_VERSION, RETRIEVER_URL, ROOT, WORK, expose_upstream, read_jsonl, upstream_path

OLD_URL = "http://127.0.0.1:19200"


class Rest7:
    def __init__(self, session, base_url):
        self.session = session
        self.base_url = base_url

    def request(self, method, path, *, timeout=45, **kwargs):
        response = self.session.request(method, self.base_url + path, timeout=timeout, **kwargs)
        response.raise_for_status()
        return response.json()

    def search(self, index, body):
        return self.request("POST", f"/{index}/_search", json=body)


def index_corpus(old, mapping):
    from build_index import make_musique_documents

    result = old.session.head(OLD_URL + "/musique", timeout=20)
    if result.status_code == 404:
        old.request("PUT", "/musique", json={"mappings": mapping})
    else:
        result.raise_for_status()
        current = old.request("GET", "/musique/_mapping")["musique"]["mappings"]
        if current.get("_meta") != mapping["_meta"]:
            raise ValueError("Comparison index provenance differs.")
    count = old.request("GET", "/musique/_count")["count"]
    if count < CORPUS_COUNT:
        os.chdir(WORK)
        documents = iter(make_musique_documents("musique"))
        while batch := list(islice(documents, 500)):
            rows = []
            for document in batch:
                rows.extend((
                    json.dumps({"index": {"_index": "musique", "_id": document["_id"]}}),
                    json.dumps(document["_source"], ensure_ascii=False),
                ))
            response = old.request("POST", "/_bulk", timeout=120, data=("\n".join(rows) + "\n").encode(),
                                   headers={"Content-Type": "application/x-ndjson"})
            if response["errors"]:
                raise ValueError("Elasticsearch 7 bulk index failed.")
        old.request("POST", "/musique/_refresh")
        count = old.request("GET", "/musique/_count")["count"]
    if count != CORPUS_COUNT:
        raise ValueError(f"Elasticsearch 7 index count mismatch: {count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", type=Path, default=ROOT / "results/phase2/smoke_test.jsonl")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    smoke = list(read_jsonl(args.smoke))
    expose_upstream(upstream_path())
    from elasticsearch_retriever import ElasticsearchRetriever
    from unified_retriever import UnifiedRetriever

    session = requests.Session()
    session.trust_env = False
    old = Rest7(session, OLD_URL)
    old_info = old.request("GET", "/")
    fresh = Rest7(session, ES_URL)
    fresh_info = fresh.request("GET", "/")
    if (old_info["cluster_name"], old_info["version"]["number"]) != ("adaptive-rag-phase2-compare7", "7.10.2"):
        raise ValueError("Unexpected Elasticsearch 7 comparison instance.")
    if (fresh_info["cluster_name"], fresh_info["version"]["number"]) != ("adaptive-rag-phase2", ES_VERSION):
        raise ValueError("Unexpected Elasticsearch 8 instance.")
    mapping = fresh.request("GET", "/musique/_mapping")["musique"]["mappings"]
    index_corpus(old, mapping)
    analyzer = {"analyzer": "english", "text": "The runners were running through England's forests."}
    tokens = [[t["token"] for t in es.request(
        "POST", "/musique/_analyze", json=analyzer,
    )["tokens"]] for es in (old, fresh)]

    retriever = UnifiedRetriever.__new__(UnifiedRetriever)
    retriever._elasticsearch_retriever = ElasticsearchRetriever.__new__(ElasticsearchRetriever)
    retriever._elasticsearch_retriever._es = old
    seen = {}
    for row in smoke:
        for event in row["events"]:
            if event["kind"] == "retrieval":
                request = event["request"]
                seen.setdefault(json.dumps(request, sort_keys=True), request)
    if not seen:
        raise ValueError("There were no live BM25 queries to compare.")
    comparison = []
    for request in seen.values():
        arguments = {k: v for k, v in request.items() if k != "retrieval_method"}
        hits7 = retriever.retrieve_from_elasticsearch(**arguments)
        response = session.post(RETRIEVER_URL + "/retrieve/", json=request, timeout=60)
        response.raise_for_status()
        hits8 = response.json()["retrieval"]
        ids7, ids8 = ([hit["id"] for hit in hits] for hits in (hits7, hits8))
        scores7, scores8 = ({hit["id"]: hit["score"] for hit in hits} for hits in (hits7, hits8))
        common = scores7.keys() & scores8.keys()
        comparison.append({
            "query": arguments["query_text"], "top_k": arguments["max_hits_count"],
            "same_ordered_ids": ids7 == ids8, "common_ids": len(common),
            "max_common_score_delta": max((abs(scores7[i] - scores8[i]) for i in common), default=None),
            "ids_7": ids7, "ids_8": ids8,
        })
    report = {
        "checked_at": now(), "index_count_each": CORPUS_COUNT,
        "versions": [es["version"]["number"] for es in (old_info, fresh_info)],
        "lucene_versions": [es["version"]["lucene_version"] for es in (old_info, fresh_info)],
        "english_analyzer_tokens": tokens,
        "same_ordered_results": sum(r["same_ordered_ids"] for r in comparison),
        "comparisons": comparison,
    }
    flush_json(output, report)
    print(json.dumps({"queries": len(comparison), "same_ordered_results": report["same_ordered_results"]}))


if __name__ == "__main__":
    main()
