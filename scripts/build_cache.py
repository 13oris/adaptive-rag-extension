import argparse
import subprocess
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.io import read_json, write_csv, write_json, write_rows
from adaptive_rag_extension.replay import build


def main():
    parser = argparse.ArgumentParser(description="Align QA and strategy outputs and build deterministic gzip JSONL.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--upstream", type=Path, default=ROOT / "upstream/Adaptive-RAG")
    parser.add_argument("--tables", type=Path, default=ROOT / "results/tables")
    args = parser.parse_args()
    pinned = read_json(ROOT / "data/manifests/sources.json")["commit"]
    head = subprocess.check_output(["git", "-C", str(args.upstream), "rev-parse", "HEAD"], text=True).strip()
    if head != pinned:
        raise ValueError(f"Expected upstream {pinned}, found {head}")
    rows, audit = build(
        args.data_root / "raw/expanded", args.upstream.resolve(), ROOT / "configs", args.data_root / "cache/raw_gold"
    )
    write_rows(args.data_root / "processed/replay.jsonl.gz", rows)
    write_json(args.tables / "alignment_audit.json", audit)
    write_csv(args.tables / "coverage.csv", audit["coverage"])
    print(f"Wrote {len(rows)} replay rows, {sum(r['status'] == 'valid' for r in rows)} aligned and scored")


if __name__ == "__main__":
    main()
