"""Opt-in FLAN-T5-XL generation with a reduced corpus of released development contexts."""
import argparse
import hashlib
from pathlib import Path
import re
from time import perf_counter

import joblib
import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import CountVectorizer

from _common import ROOT
from adaptive_rag_extension.io import digest, read_json, read_lines, write_csv, write_json
from adaptive_rag_extension.metrics import score
from adaptive_rag_extension.study_policy import StrategySelector
from run_strategy_study import timed_route


class ReducedBM25:
    def __init__(self, docs):
        self.docs = list(dict.fromkeys(docs))
        self.words = CountVectorizer()
        counts = self.words.fit_transform([f"{title} {text}" for title, text in self.docs]).tocsr()
        lengths = np.asarray(counts.sum(axis=1)).ravel()
        df = np.bincount(counts.indices, minlength=counts.shape[1])
        self.idf = np.log1p((counts.shape[0] - df + 0.5) / (df + 0.5))
        scale = 1.5 * (0.25 + 0.75 * lengths / lengths.mean())
        norms = np.repeat(scale, np.diff(counts.indptr))
        values = 2.5 * counts.data / (counts.data + norms)
        self.matrix = csr_matrix((values, counts.indices, counts.indptr), shape=counts.shape)

    def search(self, query, count):
        terms = self.words.transform([query]).indices
        values = np.asarray(self.matrix[:, terms] @ self.idf[terms]).ravel()
        found = np.argsort(-values, kind="stable")[:count]
        return [self.docs[i] for i in found if values[i] > 0]


def demonstrations(upstream, dataset, contextual, reasoning):
    context = "gold_with_1_distractors" if contextual else "no"
    kind = "cot" if reasoning else "direct"
    path = upstream / "prompts" / dataset / f"{context}_context_{kind}_qa_flan_t5.txt"
    return re.split(r"(?m)^# METADATA:.*$", path.read_text())[1:]


def pilot_sample(rows, datasets, per_dataset):
    samples = []
    for dataset in datasets:
        candidates = [row for row in rows if row["dataset"] == dataset]
        ordered = sorted(candidates, key=lambda r: hashlib.sha256(
            ("flan-xl-pilot-v1:" + dataset + ":" + r["question_id"]).encode()).hexdigest())
        samples.extend(ordered[:per_dataset])
    return samples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--study", type=Path, required=True)
    parser.add_argument("--upstream", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="Immutable Hugging Face FLAN-T5-XL commit")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--per-dataset", type=int, choices=(1, 2), default=1)
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        parser.error("Supply a 40-character Hugging Face commit ID")
    import torch
    import transformers

    lock = read_json(args.study / "lock.json")
    spec = lock["models"]["flan_t5_xl"]
    checkpoint = args.study / spec["estimator_file"]
    if digest(checkpoint) != spec["estimator_sha256"]:
        raise ValueError("Estimator hash mismatch")
    split_file = args.study / "split.json"
    replay = args.data_root / "processed/replay.jsonl.gz"
    if digest(split_file) != lock["split_sha256"] or digest(replay) != lock["cache_sha256"]:
        raise ValueError("Input files differ from the frozen study")
    heads = joblib.load(checkpoint)
    clean = StrategySelector("clean_argmax")
    op = next(row for row in spec["policies"] if row["name"] == "proposed_bc" and row["budget"] == 1)
    policy = StrategySelector("proposed_bc", op["coefficient"])
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA has not been assigned to this runtime")
    dtype = torch.float16 if args.device == "cuda" else torch.float32
    model_id = "google/flan-t5-xl"
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=args.revision)
    model = transformers.AutoModelForSeq2SeqLM.from_pretrained(
        model_id, revision=args.revision, torch_dtype=dtype).to(args.device).eval()
    datasets = lock["config"]["datasets"]
    test = [row for row in read_json(split_file) if row["assigned"] == "test"]
    picked = pilot_sample(test, datasets, args.per_dataset)
    processed = args.data_root / "raw/expanded/processed_data"
    index_time = {}
    indices = {}
    for dataset in datasets:
        dev = read_lines(processed / dataset / "dev_500_subsampled.jsonl")
        docs = [(p.get("title", ""), p["paragraph_text"]) for query in dev for p in query["contexts"]]
        started = perf_counter()
        indices[dataset] = ReducedBM25(docs)
        index_time[dataset] = {"passages": len(indices[dataset].docs), "build_seconds": perf_counter() - started}
    refs = {(row["dataset"], row["question_id"]): row["ground_truth_answers"] for row in read_lines(replay)
            if row["llm"] == "flan_t5_xl" and row["split"] == "test" and row["strategy"] == "A"}

    def synchronize():
        if args.device == "cuda":
            torch.cuda.synchronize()

    def generate(dataset, question, contexts, reasoning=False):
        prefix = ("Answer the following question by reasoning step-by-step."
                  if reasoning else "Answer the following question.")
        selected = list(contexts)
        question_part = f"Q: {prefix}\\n{question}\\nA:"
        passage_text = "\\n\\n".join(f"Wikipedia Title: {title}\\n{text}" for title, text in selected)
        while selected and len(tokenizer(passage_text + "\\n\\n" + question_part).input_ids) > 6000:
            selected.pop()
            passage_text = "\\n\\n".join(f"Wikipedia Title: {title}\\n{text}" for title, text in selected)
        suffix = f"{passage_text}\\n\\n{question_part}".lstrip()
        demos = demonstrations(args.upstream, dataset, bool(contexts), reasoning)
        while demos and len(tokenizer("\n\n".join(demos) + "\n\n" + suffix).input_ids) > 6000:
            demos.pop()
        prompt = "\n\n".join(demos) + "\n\n" + suffix
        start = perf_counter()
        batch = tokenizer(prompt, truncation=True, max_length=6000, return_tensors="pt").to(args.device)
        synchronize()
        with torch.inference_mode():
            generated = model.generate(**batch, max_new_tokens=200, do_sample=False)
        synchronize()
        answer = tokenizer.decode(generated[0], skip_special_tokens=True).strip()
        return answer, 1000 * (perf_counter() - start), int(batch.input_ids.shape[1]), int(generated.shape[1] - 1)

    def execute(arm, dataset, q):
        retrieved = []
        retrieval_ms = generation_ms = 0.0
        input_tokens = output_tokens = retrieval_calls = generation_calls = 0
        search_query = q
        rounds, top_k = (0, 0) if arm == 0 else (1, 15) if arm == 1 else (2, 6)
        for _ in range(rounds):
            start = perf_counter()
            retrieved = list(dict.fromkeys([*retrieved, *indices[dataset].search(search_query, top_k)]))[:15]
            retrieval_ms += 1000 * (perf_counter() - start)
            retrieval_calls += 1
            if arm == 2:
                chain, elapsed, in_count, out_count = generate(dataset, q, retrieved, reasoning=True)
                generation_ms += elapsed
                input_tokens += in_count
                output_tokens += out_count
                generation_calls += 1
                search_query = q + " " + chain
        answer, elapsed, in_count, out_count = generate(dataset, q, retrieved)
        return answer, retrieval_ms, generation_ms + elapsed, retrieval_calls, generation_calls+1, input_tokens+in_count, output_tokens+out_count

    for arm in range(3):
        execute(arm, datasets[0], "What is the capital of France?")
    rows = []
    for row in picked:
        question = row["question"]
        start = perf_counter()
        classifier_arm = int(timed_route(heads, clean, question)[0])
        classifier_ms = 1000 * (perf_counter() - start)
        total_start = perf_counter()
        arm = int(timed_route(heads, policy, question)[0])
        route_ms = 1000 * (perf_counter() - total_start)
        answer, retrieve, generation, retrieval_calls, generation_calls, inputs, outputs = execute(arm, row["dataset"], question)
        total = 1000 * (perf_counter() - total_start)
        quality = score(answer, refs[row["dataset"], row["question_id"]], row["dataset"], args.upstream.resolve())
        rows.append({"dataset": row["dataset"], "question_id": row["question_id"], "arm": "ABC"[arm],
                     "clean_classifier_arm": "ABC"[classifier_arm], "answer": answer, "em": quality["exact_match"],
                     "f1": quality["f1"], "clean_classifier_reference_ms": classifier_ms, "selector_ms": route_ms,
                     "retrieval_ms": retrieve, "generation_ms": generation, "total_ms": total,
                     "retrieval_calls": retrieval_calls, "generation_calls": generation_calls,
                     "input_tokens": inputs, "output_tokens": outputs})
        write_csv(args.output / "flan_xl_reduced_pilot.csv", rows)
    write_json(args.output / "flan_xl_reduced_manifest.json", {
        "mode": "reduced_corpus_development_contexts", "model": model_id, "revision": args.revision,
        "historical_revision_known": False, "device": args.device,
        "device_name": torch.cuda.get_device_name() if args.device == "cuda" else "CPU",
        "dtype": str(dtype), "batch_size": 1, "max_new_tokens": 200, "sample": picked,
        "warmup_runs": 3, "match_prompt_selection_to_original": False,
        "C_retrieval_rounds": 2, "reduced_index": index_time, "seed": 42,
        "torch": torch.__version__, "transformers": transformers.__version__})


if __name__ == "__main__":
    main()
