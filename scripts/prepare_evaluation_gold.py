import argparse
import json
import zipfile
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.artifacts import download
from adaptive_rag_extension.io import digest, index, read_json, read_lines, write_json


def two_wiki(archive, expected):
    with zipfile.ZipFile(archive) as bundle:
        with bundle.open("data_ids/dev.json") as stream:
            records = index(json.load(stream), lambda row: row["_id"])
        missing = expected - records.keys()
        if missing:
            raise ValueError(f"Missing 2Wiki raw gold for {len(missing)} replay records")
        selected = {qid: records[qid] for qid in sorted(expected)}
        entities = {row["answer_id"] for row in selected.values()}
        aliases = {}
        with bundle.open("data_ids/id_aliases.json") as stream:
            for line in stream:
                row = json.loads(line)
                if row["Q_id"] in entities:
                    aliases[row["Q_id"]] = row["aliases"] + row["demonyms"]
    return {qid: sorted({row["answer"], *aliases.get(row["answer_id"], [])})
            for qid, row in selected.items()}


def main():
    parser = argparse.ArgumentParser(description="Prepare original answer aliases for replay.")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--two-wiki", type=Path)
    parser.add_argument("--download-two-wiki", action="store_true")
    parser.add_argument("--musique", type=Path, help="Official musique_ans_v1.0_dev.jsonl")
    args = parser.parse_args()
    gold_root = args.data_root / "cache/raw_gold"
    two_wiki_zip = args.two_wiki
    if args.download_two_wiki and not (gold_root / "2wikimultihopqa.json").is_file():
        two_wiki_zip = args.data_root / "raw/archives/2wiki.zip"
        dataset_manifest = read_json(ROOT / "data/manifests/sources.json")["raw_two_wiki"]
        download(dataset_manifest, two_wiki_zip)
    if two_wiki_zip:
        reference = read_json(ROOT / "data/manifests/sources.json")["raw_two_wiki"]
        if two_wiki_zip.stat().st_size != reference["bytes"] or digest(two_wiki_zip) != reference["sha256"]:
            raise ValueError(f"2Wiki archive does not match the pinned release: {two_wiki_zip}")
        expected = {row["question_id"] for row in read_lines(
            args.data_root / "raw/expanded/processed_data/2wikimultihopqa/test_subsampled.jsonl"
        )}
        golds = two_wiki(two_wiki_zip, expected)
        write_json(gold_root / "2wikimultihopqa.json", golds)
        print(f"2Wiki test answer aliases aligned for {len(golds)} questions")
    if args.musique:
        records = index(read_lines(args.musique), lambda row: row["id"])
        expected = {row["question_id"] for row in read_lines(
            args.data_root / "raw/expanded/processed_data/musique/test_subsampled.jsonl"
        )}
        missing = expected - records.keys()
        if missing:
            raise ValueError(f"Missing MuSiQue raw gold for {len(missing)} replay records")
        golds = {}
        for qid in sorted(expected):
            row = records[qid]
            if not row["answerable"]:
                raise ValueError(f"Unexpected unanswerable record in the MuSiQue answerable subset: {qid}")
            golds[qid] = [row["answer"], *row["answer_aliases"]]
        write_json(gold_root / "musique.json", golds)
        print(f"MuSiQue test answer aliases aligned for {len(golds)} questions")


if __name__ == "__main__":
    main()
