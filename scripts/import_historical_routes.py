import argparse
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.io import read_json, write_rows


def main():
    parser = argparse.ArgumentParser(description="Convert an authentic upstream dict_id_pred_results.json.")
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--llm", choices=("flan_t5_xl", "flan_t5_xxl", "gpt"), required=True)
    parser.add_argument("--split", choices=("dev_500", "test"), default="test")
    args = parser.parse_args()
    rows = []
    for qid, item in sorted(read_json(args.input).items()):
        label = item["prediction"]
        if label not in {"A", "B", "C"}:
            raise ValueError(f"Unexpected label for {qid}: {label}")
        rows.append({"question_id": qid, "dataset": item["dataset_name"], "split": args.split,
                     "llm": args.llm, "classifier_prediction": label})
    write_rows(args.output, rows)


if __name__ == "__main__":
    main()
