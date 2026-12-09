"""Record actual device, output and peak memory for pinned model diagnostics."""
import argparse
import csv
import json
from pathlib import Path

from _colab_models import classify, generate, load
from colab_runs import cohort, verify_adapter
from _phase2 import upstream_path
from colab_rosters import CONFIG, PHASE4
from adaptive_rag_extension.io import write_json


def classifier(args):
    provenance = verify_adapter(args.adapter)
    rows = cohort(args, upstream_path())[:10]
    model, tokenizer, metadata = load("t5-large", args.device, adapter=args.adapter)
    probe = {"dataset": "probe", "question_id": "warmup", "question": "What is the capital of France?"}
    warmup = next(classify(model, tokenizer, args.device, [probe], 1))
    results = list(classify(model, tokenizer, args.device, [{**r, "question":r["question_text"]} for r in rows], 1))
    with (PHASE4 / "classifier_probabilities.csv").open() as stream:
        old = {r["question_id"]: r for r in csv.DictReader(stream)}
    delta = [abs(r["probabilities"][c] - float(old[r["question_id"]][f"p_{c.lower()}"])) for r in results for c in "ABC"]
    return {"status": "pass", "adapter": provenance, "load": metadata, "warmup": warmup, "rows": results,
            "mps_argmax_matches": sum(r["argmax"] == old[r["question_id"]]["argmax_label"] for r in results),
            "mps_probability_max_abs_delta": max(delta)}


def generator(args):
    model, tokenizer, metadata = load("flan-t5-xl", args.device, attention=args.attention)
    small = "Question: What is the capital of France?\nAnswer:"
    warmup = generate(model, tokenizer, args.device, small, max_length=8)
    long = ("The library records and archive catalogs list many authors, books, and publication dates. " * 340
            + "\nQuestion: What is the capital of France?\nAnswer:")
    n = len(tokenizer(long, verbose=False).input_ids)
    if not 4500 < n <= 6000:
        raise ValueError(f"Long fixture unexpectedly has {n} tokens.")
    results = {"short": generate(model, tokenizer, args.device, small, max_length=16)}
    if not args.short_only:
        results["long"] = generate(model, tokenizer, args.device, long, max_length=16)
    return {"status": "pass", "load": metadata, "warmup": warmup, "cases": results}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=("classifier", "generator"))
    p.add_argument("--device", choices=("cuda", "mps", "cpu"), default="cuda")
    p.add_argument("--attention", choices=("original", "blocked"))
    p.add_argument("--adapter", type=Path)
    p.add_argument("--musique", type=Path)
    p.add_argument("--short-only", action="store_true")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.attention = args.attention or ("blocked" if args.device == "mps" else "original")
    args.dataset = "musique"
    args.manifest = CONFIG / "benchmark_manifest.json"
    args.two_wiki = None
    try:
        report = classifier(args) if args.model == "classifier" else generator(args)
    except Exception as error:
        write_json(args.output, {"status": "failed", "device": args.device, "attention": args.attention,
                                 "error": f"{type(error).__name__}: {error}"})
        raise
    write_json(args.output, report)
    print(json.dumps({k:v for k,v in report.items() if k not in ("warmup","rows","cases")}, indent=2))


if __name__ == "__main__":
    main()
