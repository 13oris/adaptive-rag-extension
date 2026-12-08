"""Phase 3 paths, reproducibility settings and artifact helpers."""
import json
import os
from pathlib import Path
import socket

from _local_m3 import ROOT

WORK = Path(os.environ.get("PHASE3_WORK", ROOT / ".cache-local-m3/phase3")).resolve()
RESULTS = ROOT / "results/phase3"
SPLITS = WORK / "splits"
SEED = 13370
NEAR_THRESHOLD = 0.95
LABELS = "ABC"
MAX_INPUT = 384
GENERATOR = "flan_t5_xl"
DATASETS = ("squad", "nq", "trivia", "musique", "hotpotqa", "2wikimultihopqa")

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("MPLCONFIGDIR", str(WORK / "matplotlib"))


def assert_generator_off():
    with socket.socket() as client:
        client.settimeout(1)
        if client.connect_ex(("127.0.0.1", 8010)) == 0:
            raise RuntimeError("Stop the local FLAN-T5-XL service before loading the classifier.")


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".partial")
    with pending.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)
