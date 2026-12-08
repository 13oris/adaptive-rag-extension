import argparse
import subprocess
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.artifacts import prepare
from adaptive_rag_extension.io import read_json, write_json


def main():
    parser = argparse.ArgumentParser(description="Fetch and verify the pinned upstream archives.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--upstream", type=Path, default=ROOT / "upstream/Adaptive-RAG")
    parser.add_argument("--fetch-upstream", action="store_true")
    args = parser.parse_args()
    manifest = ROOT / "data/manifests/sources.json"
    sources = read_json(manifest)
    log_path = args.data_root / "cache/archive_inventory.json"
    if args.fetch_upstream and not args.upstream.exists():
        args.upstream.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "init", "-q", str(args.upstream)], check=True)
    if args.fetch_upstream:
        fetched = subprocess.run(
            ["git", "-C", str(args.upstream), "rev-parse", "HEAD"], capture_output=True, text=True,
        )
        if fetched.returncode or fetched.stdout.strip() != sources["commit"]:
            subprocess.run(["git", "-C", str(args.upstream), "fetch", "--depth", "1", sources["repository"], sources["commit"]], check=True)
            subprocess.run(["git", "-C", str(args.upstream), "checkout", "--detach", sources["commit"]], check=True)
    checkout = args.upstream if (args.upstream / "predictions.tar.gz").is_file() else None
    inventory = prepare(manifest, args.data_root, checkout)
    write_json(log_path, inventory)
    for name, info in inventory.items():
        print(f"{name}: {info['bytes']} bytes, {info['members']} entries; verified SHA-256")


if __name__ == "__main__":
    main()
