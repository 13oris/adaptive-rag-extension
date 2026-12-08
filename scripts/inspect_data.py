import argparse
from collections import Counter
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.io import read_json, read_lines, write_json


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--report", type=Path, default=ROOT / "results/tables/artifact_inventory.json")
    args = parser.parse_args()
    raw = args.data_root / "raw/expanded"
    details = {"archives": read_json(args.data_root / "cache/archive_inventory.json")}
    details["qa_splits"] = {}
    for path in sorted((raw / "processed_data").glob("*/*.jsonl")):
        records = list(read_lines(path))
        details["qa_splits"][str(path.relative_to(raw))] = {
            "rows": len(records), "fields": sorted({key for record in records for key in record}),
            "sample_id": records[0]["question_id"],
        }
    details["classifier_files"] = {}
    for path in sorted((raw / "classifier/data").rglob("*.json")):
        records = read_json(path)
        details["classifier_files"][str(path.relative_to(raw))] = {
            "rows": len(records), "fields": sorted(records[0]),
            "label_counts": dict(Counter(row["answer"] for row in records)),
        }
    details["prediction_file_types"] = {}
    for split in sorted((raw / "predictions").iterdir()):
        if not split.is_dir():
            continue
        details["prediction_file_types"][split.name] = dict(Counter(
            path.name.split("__")[0] if "__" in path.name else path.name
            for path in split.rglob("*") if path.is_file()
        ))
    write_json(args.report, details)
    print(f"Wrote artifact inventory to {args.report}")


if __name__ == "__main__":
    main()
