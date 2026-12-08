"""Reuse the original BM25 query and ranking behind its loopback API."""
from time import perf_counter

from elasticsearch import Elasticsearch
from fastapi import FastAPI, HTTPException

from _phase2 import ES_URL, ES_VERSION, expose_upstream, upstream_path

expose_upstream(upstream_path())
from elasticsearch_retriever import ElasticsearchRetriever
from unified_retriever import UnifiedRetriever

es = Elasticsearch(ES_URL, request_timeout=30)
info = es.info()
if info["cluster_name"] != "adaptive-rag-phase2" or info["version"]["number"] != ES_VERSION:
    raise RuntimeError("Unexpected Elasticsearch cluster or version.")

# Only the client wiring changed for Elasticsearch 8. The upstream query and ranker run directly.
retriever = UnifiedRetriever.__new__(UnifiedRetriever)
retriever._elasticsearch_retriever = ElasticsearchRetriever.__new__(ElasticsearchRetriever)
retriever._elasticsearch_retriever._es = es

app = FastAPI()


@app.get("/")
def index():
    return {
        "service": "phase2-music-bm25", "model": "BM25",
        "elasticsearch": info["version"]["number"], "lucene": info["version"]["lucene_version"],
    }


@app.post("/retrieve/")
def retrieve(arguments: dict):
    if arguments.pop("retrieval_method", None) != "retrieve_from_elasticsearch":
        raise HTTPException(422, "The local endpoint supports the upstream BM25 retrieval method.")
    if arguments.get("corpus_name") != "musique":
        raise HTTPException(422, "The Phase 2 index is MuSiQue.")
    start = perf_counter()
    hits = retriever.retrieve_from_elasticsearch(**arguments)
    seconds = perf_counter() - start
    return {"retrieval": hits, "time_in_seconds": round(seconds, 1), "retrieval_time_s": seconds}
