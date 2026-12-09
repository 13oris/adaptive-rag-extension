"""Paths, configuration and provenance for the MuSiQue live reproduction."""
import ast
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from _local_m3 import ROOT

UPSTREAM_SHA = "0c88670af8707667eb5c1163151bb5ce61b14acb"
WORK = Path(os.environ.get("PHASE2_WORK", ROOT / ".cache-local-m3/phase2")).resolve()
ES_URL = "http://127.0.0.1:9200"
RETRIEVER_URL = "http://127.0.0.1:8000"
LLM_URL = "http://127.0.0.1:8010"
ES_VERSION = "8.19.9"
CORPUS_COUNT = 139416
MUSIQUE_SHA256 = "98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd"
MUSIQUE_DRIVE = (
    "https://drive.usercontent.google.com/download?"
    "id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&export=download&confirm=t"
)
STRATEGIES = {"A": "nor_qa", "B": "oner_qa", "C": "ircot_qa"}


def upstream_path():
    path = Path(os.environ.get("ADAPTIVE_RAG_UPSTREAM", ROOT / "upstream/Adaptive-RAG")).resolve()
    commit = subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()
    if commit != UPSTREAM_SHA:
        raise ValueError(f"Expected upstream {UPSTREAM_SHA}, found {commit}.")
    subprocess.run(["git", "-C", path, "diff", "--quiet", "HEAD", "--"], check=True)
    return path


def expose_upstream(path):
    sys.path.insert(0, str(path))
    sys.path.insert(0, str(path / "retriever_server"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield json.loads(line)


def prompt_set_one(upstream, dataset="musique"):
    module = ast.parse((upstream / "run.py").read_text())
    assignment = next(
        node for node in module.body if isinstance(node, ast.Assign)
        and any(isinstance(target, ast.Name) and target.id == "dataset_to_prompt_set_to_qids"
                for target in node.targets)
    )
    return ast.literal_eval(assignment.value)[dataset]["1"]
