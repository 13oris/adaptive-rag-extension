import argparse
from pathlib import Path

from _common import ROOT
from adaptive_rag_extension.classifier import label_tokens, score_batch
from adaptive_rag_extension.io import digest, index, read_json, read_lines, write_json, write_rows


def main():
    parser = argparse.ArgumentParser(description="Generate historical-rule T5 probabilities with resumable batch files.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Local fine-tuned Transformers checkpoint")
    parser.add_argument("--llm", choices=("flan_t5_xl", "flan_t5_xxl", "gpt"), required=True)
    parser.add_argument("--data-root", type=Path, default=ROOT / "data")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--split", choices=("dev_500", "test"), default="test")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    if not args.checkpoint.is_dir():
        parser.error("Provide a local fine-tuned checkpoint directory with tokenizer and model files")
    if args.batch_size < 1 or (args.limit is not None and args.limit < 1):
        parser.error("Batch size and limit must be positive")

    import torch
    import transformers
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    source = args.data_root / "processed/replay.jsonl.gz"
    inputs = index(
        ({"dataset": row["dataset"], "question_id": row["question_id"], "question": row["question"],
          "split": args.split, "llm": args.llm}
         for row in read_lines(source) if row["strategy"] == "A" and row["split"] == args.split and row["llm"] == args.llm),
        lambda row: (row["dataset"], row["question_id"]),
    )
    rows = [inputs[key] for key in sorted(inputs)][:args.limit]
    if not rows:
        raise ValueError("No classifier questions to score")

    fingerprints = {path.name: digest(path) for path in sorted(args.checkpoint.iterdir())
                    if path.is_file() and path.suffix in {".json", ".model", ".safetensors", ".bin", ".txt"}}
    manifest = {
        "checkpoint_files": fingerprints, "replay_sha256": digest(source), "llm": args.llm,
        "split": args.split, "rows": len(rows), "batch_size": args.batch_size, "device": args.device,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "classifier_source_sha256": digest(Path(__file__).resolve().parent.parent / "src/adaptive_rag_extension/classifier.py"),
    }
    manifest_file = args.output / "run.json"
    if manifest_file.exists() and manifest != read_json(manifest_file):
        raise ValueError("Resume metadata mismatch; use a new output directory for changed inputs or settings")
    write_json(manifest_file, manifest)
    routes, diagnostics = [], []
    model = tokenizer = None
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start:start + args.batch_size]
        path = args.output / "batches" / f"{start:06d}.jsonl"
        keys = [{k: v for k, v in row.items() if k != "question"} for row in batch]
        if path.exists():
            saved = list(read_lines(path))
            if [row["key"] for row in saved] != keys:
                raise ValueError(f"Resume batch alignment failed: {path}")
        else:
            if model is None:
                tokenizer = AutoTokenizer.from_pretrained(args.checkpoint, use_fast=True, local_files_only=True)
                model = AutoModelForSeq2SeqLM.from_pretrained(args.checkpoint, local_files_only=True).to(args.device).eval()
                if model.config.model_type != "t5":
                    raise ValueError("The original classifier architecture is T5")
                ids, eos = label_tokens(tokenizer)
                print(f"Verified A/B/C token IDs {ids}, EOS {eos}")
            scored = score_batch(model, tokenizer, [row["question"] for row in batch], args.device)
            saved = [{"key": key, "route": route, "scores": values}
                     for key, (route, values) in zip(keys, scored, strict=True)]
            write_rows(path, saved)
            print(f"Scored {start + len(batch)}/{len(rows)}", flush=True)
        routes.extend({**row["key"], **row["route"]} for row in saved)
        diagnostics.extend({**row["key"], **row["scores"]} for row in saved)
    write_rows(args.output / "routes.jsonl.gz", routes)
    write_rows(args.output / "class_scores.jsonl.gz", diagnostics)
    print(f"Exported {len(routes)} classifier records. Probabilities are conditional on A/B/C and uncalibrated.")


if __name__ == "__main__":
    main()
