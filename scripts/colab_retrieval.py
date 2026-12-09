"""Build and verify complete upstream BM25 corpora on a single Colab disk."""
import argparse
from glob import glob
import gzip
import json
import os
from pathlib import Path
import shutil
import tarfile
from time import perf_counter
from types import SimpleNamespace
import zipfile

from elasticsearch import Elasticsearch
from elasticsearch.helpers import streaming_bulk
import requests

from _common import ROOT
from _phase2 import ES_URL, ES_VERSION, MUSIQUE_SHA256, UPSTREAM_SHA, expose_upstream, sha256, upstream_path
from adaptive_rag_extension.io import write_json

COUNTS = {"wiki": 21015324, "hotpotqa": 5233329, "2wikimultihopqa": 430225, "musique": 139416}
DATASET_CORPUS = dict(zip(("squad", "nq", "trivia", "hotpotqa", "2wikimultihopqa", "musique"),
                         ("wiki", "wiki", "wiki", "hotpotqa", "2wikimultihopqa", "musique")))
URLS = {
    "wiki": "https://dl.fbaipublicfiles.com/dpr/wikipedia_split/psgs_w100.tsv.gz",
    "hotpotqa": "https://nlp.stanford.edu/projects/hotpotqa/enwiki-20171001-pages-meta-current-withlinks-abstracts.tar.bz2",
    "2wikimultihopqa": "https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=1",
}
SUFFIX = {"wiki": ".tsv.gz", "hotpotqa": ".tar.bz2", "musique": ".zip", "2wikimultihopqa": ".zip"}
WIKI_SHA256 = "c39b020c855a2b5c25ffef3abe4a3b6f9b829ad7dbc14ec3d163d34d7c53ea8d"
EXPECTED_HASHES = {"wiki": WIKI_SHA256, "musique": MUSIQUE_SHA256,
                   "2wikimultihopqa": "664013d34f169ed5223aedde0c8f013ac6be9568426966319240f722867c5b2d"}
ES_CLUSTER = "adaptive-rag-colab"
GIB = 2**30
MIN_BUILD_FREE = {"wiki": 55 * GIB, "hotpotqa": 20 * GIB, "2wikimultihopqa": 5 * GIB, "musique": 4 * GIB}
MAPPING = {
    "title": {"type": "text", "analyzer": "english"},
    "paragraph_text": {"type": "text", "analyzer": "english"},
    "url": {"type": "text", "analyzer": "english"},
    "paragraph_index": {"type": "integer"}, "is_abstract": {"type": "boolean"},
}


def cluster():
    es = Elasticsearch(ES_URL, request_timeout=240)
    info = es.info()
    if info["cluster_name"] != ES_CLUSTER or info["version"]["number"] != ES_VERSION:
        raise ValueError("Expected the isolated Colab ES 8.19.9 cluster.")
    return es


def index_info(es, corpus):
    es.indices.refresh(index=corpus)
    count = es.count(index=corpus)["count"]
    current = es.indices.get_mapping(index=corpus)[corpus]["mappings"]
    meta = current.get("_meta", {})
    if corpus == "musique" and meta == {"archive_sha256": MUSIQUE_SHA256, "upstream": UPSTREAM_SHA}:
        meta = {"upstream": UPSTREAM_SHA, "corpus": corpus, "source_sha256": MUSIQUE_SHA256}
    settings = es.indices.get_settings(index=corpus)[corpus]["settings"]["index"]
    digest = meta.get("source_sha256")
    properties = current.get("properties", {})
    if (count != COUNTS[corpus] or meta.get("upstream") != UPSTREAM_SHA or meta.get("corpus") != corpus
            or not digest or (corpus in EXPECTED_HASHES and digest != EXPECTED_HASHES[corpus])
            or any(properties.get(field) != expected for field, expected in MAPPING.items())
            or settings["number_of_shards"] != "1"):
        raise ValueError(f"{corpus} lacks complete official index provenance/count: {count}.")
    return {"corpus": corpus, "count": count, "metadata": meta, "primary_shards": 1,
            "store_bytes": es.indices.stats(index=corpus, metric="store")["_all"]["primaries"]["store"]["size_in_bytes"],
            "elasticsearch": ES_VERSION, "lucene": es.info()["version"]["lucene_version"],
            "uuid": settings["uuid"]}


def retriever(es, upstream):
    expose_upstream(upstream)
    from elasticsearch_retriever import ElasticsearchRetriever
    from unified_retriever import UnifiedRetriever

    adapter = UnifiedRetriever.__new__(UnifiedRetriever)
    adapter._elasticsearch_retriever = ElasticsearchRetriever.__new__(ElasticsearchRetriever)
    adapter._elasticsearch_retriever._es = es
    return adapter


def download(corpus, file):
    if corpus not in URLS:
        raise ValueError("Supply the verified MuSiQue v1.0 zip or an ES snapshot.")
    file.parent.mkdir(parents=True, exist_ok=True)
    tmp = file.with_suffix(".partial")
    with requests.get(URLS[corpus], stream=True, timeout=(20, 60)) as response:
        response.raise_for_status()
        with tmp.open("wb") as stream:
            for block in response.iter_content(2**20):
                stream.write(block)
    if corpus in EXPECTED_HASHES and sha256(tmp) != EXPECTED_HASHES[corpus]:
        raise ValueError("Downloaded archive hash differs from the pinned corpus.")
    tmp.replace(file)


def copy_stream(stream, destination):
    with destination.with_suffix(".partial").open("wb") as out:
        shutil.copyfileobj(stream, out)
    destination.with_suffix(".partial").replace(destination)


def extract(corpus, archive, work):
    base = work / "raw_data" / corpus
    base.mkdir(parents=True, exist_ok=True)
    marker = base / ".archive.sha256"
    digest = sha256(archive)
    if corpus in EXPECTED_HASHES and digest != EXPECTED_HASHES[corpus]:
        raise ValueError(f"Unexpected {corpus} archive hash: {digest}")
    if marker.exists() and marker.read_text().strip() == digest:
        return digest
    if corpus == "wiki":
        with gzip.open(archive, "rb") as stream:
            copy_stream(stream, base / "psgs_w100.tsv")
    elif corpus == "hotpotqa":
        with tarfile.open(archive, "r:bz2") as bundle:
            bundle.extractall(base, filter="data")
        original = base / "enwiki-20171001-pages-meta-current-withlinks-abstracts"
        if original.exists():
            original.rename(base / "wikpedia-paragraphs")
    else:
        with zipfile.ZipFile(archive) as bundle:
            members = ([f"data_ids/{s}.json" for s in ("train", "dev", "test")] if corpus == "2wikimultihopqa"
                       else [f"data/musique_{k}_v1.0_{s}.jsonl" for k in ("ans", "full") for s in ("dev", "test", "train")])
            for name in members:
                with bundle.open(name) as stream:
                    copy_stream(stream, base / Path(name).name)
    marker.write_text(digest + "\n")
    return digest


def build(es, upstream, corpus, archive, work):
    start = perf_counter()
    if es.indices.exists(index=corpus) and es.count(index=corpus)["count"] == COUNTS[corpus]:
        return index_info(es, corpus)
    if shutil.disk_usage(work).free < MIN_BUILD_FREE[corpus] and not (work / "raw_data" / corpus / ".archive.sha256").exists():
        raise RuntimeError(f"Free disk below the {corpus} planning floor ({MIN_BUILD_FREE[corpus]//GIB} GiB).")
    if not archive.exists():
        download(corpus, archive)
    digest = extract(corpus, archive, work)
    meta = {"upstream": UPSTREAM_SHA, "corpus": corpus, "source_sha256": digest}
    if not es.indices.exists(index=corpus):
        es.indices.create(index=corpus, settings={"number_of_shards": 1, "number_of_replicas": 0,
                          "refresh_interval": "-1"}, mappings={"_meta": meta, "properties": MAPPING})
    elif es.indices.get_mapping(index=corpus)[corpus]["mappings"].get("_meta") != meta:
        raise ValueError("Resume requires the same corpus archive and upstream revision.")
    expose_upstream(upstream)
    import build_index as original

    # Stable numeric ES IDs support idempotent retries even after re-extraction.
    original.glob = SimpleNamespace(glob=lambda path: sorted(glob(path)))
    fn = getattr(original, f"make_{corpus}_documents")
    old = Path.cwd()
    try:
        os.chdir(work)
        actions = ({**item, "_op_type": "index"} for item in fn(corpus))
        attempted = 0
        for ok, item in streaming_bulk(es, actions, chunk_size=800, max_retries=4, raise_on_error=False):
            if not ok:
                details = item.get("index", {}).get("error")
                raise RuntimeError(f"Bulk indexing failed: {details}")
            attempted += 1
            if attempted % 100000 == 0:
                print(f"{corpus}: {attempted:,} passages", flush=True)
    finally:
        os.chdir(old)
        es.indices.put_settings(index=corpus, settings={"refresh_interval": "1s"})
    report = index_info(es, corpus)
    report.update(build_wall_s=perf_counter()-start, archive_bytes=archive.stat().st_size,
                  expanded_bytes=sum(p.stat().st_size for p in (work/"raw_data"/corpus).rglob("*") if p.is_file()))
    return report


def snapshot(es, corpus, restore):
    # The operator copies a stopped, complete repository between Drive and local disk.
    es.snapshot.create_repository(name="local_colab", repository={"type": "fs",
                                                                   "settings": {"location": f"phase45-{corpus}"}})
    if restore:
        if es.indices.exists(index=corpus):
            raise ValueError("Restore into a clean index name or use the existing verified index.")
        es.snapshot.restore(repository="local_colab", snapshot=corpus, indices=corpus, wait_for_completion=True)
    else:
        index_info(es, corpus)
        es.snapshot.create(repository="local_colab", snapshot=corpus, indices=corpus,
                           include_global_state=False, wait_for_completion=True)
    return index_info(es, corpus)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("corpus", choices=COUNTS)
    p.add_argument("action", choices=("build", "check", "snapshot", "restore", "drop"))
    p.add_argument("--work", type=Path, default=Path(os.environ.get("COLAB_LOCAL", "/content/adaptive-rag-local")))
    p.add_argument("--archive", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--confirm-drop")
    a = p.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    upstream = upstream_path()
    es = cluster()
    if a.action == "drop":
        if a.confirm_drop != a.corpus:
            p.error("Use --confirm-drop with the exact corpus name.")
        index_info(es, a.corpus)
        es.indices.delete(index=a.corpus)
        return
    archive = a.archive or a.work / "archives" / (a.corpus + SUFFIX[a.corpus])
    if a.action == "build":
        report = build(es, upstream, a.corpus, archive.resolve(), a.work.resolve())
    elif a.action in ("snapshot", "restore"):
        report = snapshot(es, a.corpus, a.action == "restore")
    else:
        report = index_info(es, a.corpus)
    hits = retriever(es, upstream).retrieve_from_elasticsearch(query_text="history science and culture",
             max_hits_count=3, document_type="title_paragraph_text", corpus_name=a.corpus)
    if not hits:
        raise ValueError("Full index returned no BM25 probe hits.")
    report["probe"] = [{"title": h["title"], "id": h["id"], "score": h["score"]} for h in hits]
    report["free_bytes"] = shutil.disk_usage(a.work).free
    if a.report:
        write_json(a.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
