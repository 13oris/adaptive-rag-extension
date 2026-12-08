#!/usr/bin/env python3
"""Run real T5/FLAN generation with strict MPS placement and record evidence."""
import argparse
import gc
from dataclasses import dataclass
import os
import re
import statistics
import time

from _local_m3 import (
    MODELS, MODEL_FILES, flush_json, memory, now, require_strict_mps_settings, runtime,
)


@dataclass(frozen=True)
class Case:
    name: str
    prompt: str
    expected: str | None


SHORT = (
    ("What is the capital of France?", "The capital of France is <extra_id_0>.", "Paris"),
    ("Which planet is known as the Red Planet?", "The Red Planet is <extra_id_0>.", "Mars"),
    ("What is water's chemical formula?", "Water has the chemical formula <extra_id_0>.", "H2O"),
    ("Who wrote Hamlet?", "Hamlet was written by <extra_id_0>.", "William Shakespeare"),
    ("How many sides does a triangle have?", "A triangle has <extra_id_0> sides.", "three"),
    ("What is the largest ocean?", "The largest ocean is the <extra_id_0> Ocean.", "Pacific"),
    ("What is the first month of the year?", "The first month is <extra_id_0>.", "January"),
    ("Which gas do plants absorb in photosynthesis?", "Plants absorb <extra_id_0> during photosynthesis.", "carbon dioxide"),
    ("What is 7 times 8?", "Seven times eight equals <extra_id_0>.", "56"),
    ("On which continent is Egypt mainly located?", "Egypt is mainly located in <extra_id_0>.", "Africa"),
)
DISTRACTORS = (
    "The harbormaster published daily water levels and asked boat owners to mark damaged buoys.",
    "A volunteer group catalogued instruments and tested the batteries of the portable radios.",
    "The western workshop loaned tools to students and placed an inventory near the entrance.",
    "The market association counted visitor passes after moving the outdoor stalls to the arcade.",
    "During the spring survey, gardeners measured soil moisture around the village orchard.",
    "The library collected navigation manuals and taught new readers to use the archive catalogue.",
    "A courier crossed the ridge before dusk and delivered letters to the northern post office.",
    "Several footpaths were closed temporarily while builders inspected the stone retaining walls.",
    "The town museum sorted donated maps according to the year in which they were printed.",
    "The ferry crew logged departure times and moved the maintenance window to the afternoon.",
    "The survey team photographed old signboards so the municipality could replace damaged signs.",
    "On weekdays the observatory opened an hour after sunrise and offered demonstrations for visitors.",
)
EVIDENCE = (
    "The Ember Archive moved to Larkhaven after the flood. The archive accepts letters from residents every Tuesday.",
    "Larkhaven stands on the Juniper River. Trade boats used the river to carry pottery into the village.",
)


def short_cases(is_base):
    return [
        Case(f"short_{index:02}", fill if is_base else qa, expected)
        for index, (qa, fill, expected) in enumerate(SHORT, 1)
    ]


def long_case(tokenizer, is_base, budget):
    question = (
        "The Ember Archive's new town stands on the <extra_id_0> River."
        if is_base else
        "Question: Which river is the town that houses the Ember Archive located on?\nAnswer:"
    )
    passages = list(EVIDENCE)
    for index in range(100):
        distractor = f"Field note {index + 1}. {DISTRACTORS[index % len(DISTRACTORS)]}"
        proposed = list(passages)
        proposed.insert(len(proposed) // 2 if index % 2 else 0, distractor)
        candidate = "Context:\n" + "\n\n".join(proposed) + "\n\n" + question
        if len(tokenizer(candidate, verbose=False)["input_ids"]) > budget:
            break
        passages = proposed
    prompt = "Context:\n" + "\n\n".join(passages) + "\n\n" + question
    return Case(f"context_budget_{budget}", prompt, "Juniper")


def sync(torch, device):
    if device == "mps":
        torch.mps.synchronize()


def load(torch, name, device, precision, report):
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    repo, revision = MODELS[name]
    options = {"revision": revision, "local_files_only": True, "token": False}
    tokenizer_start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(repo, use_fast=False, legacy=True, **options)
    report["tokenizer_load_s"] = time.perf_counter() - tokenizer_start
    sync(torch, device)
    start = time.perf_counter()
    dtype = {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[precision]
    model = AutoModelForSeq2SeqLM.from_pretrained(
        repo, dtype=dtype, device_map={"": device}, low_cpu_mem_usage=True,
        use_safetensors=True, **options,
    ).eval()
    sync(torch, device)
    report["model_load_s"] = time.perf_counter() - start
    report["parameter_devices"] = sorted({str(parameter.device) for parameter in model.parameters()})
    report["parameter_dtypes"] = sorted({str(parameter.dtype) for parameter in model.parameters()})
    dtype_counts = {}
    for parameter_name, parameter in model.named_parameters():
        actual_dtype = str(parameter.dtype)
        dtype_counts[actual_dtype] = dtype_counts.get(actual_dtype, 0) + parameter.numel()
        # Transformers keeps T5 feed-forward output projections in FP32 for FP16 loading.
        retained_fp32 = precision == "fp16" and ".wo." in parameter_name and parameter.dtype == torch.float32
        if parameter.device.type != device or (parameter.dtype != dtype and not retained_fp32):
            raise RuntimeError(f"Unexpected placement for {parameter_name}: {parameter.device}, {actual_dtype}.")
    report["parameter_counts_by_dtype"] = dtype_counts
    report["parameter_count"] = sum(dtype_counts.values())
    report["status"] = "loaded"
    report["after_load"] = memory(torch, host=True)
    return model, tokenizer


def generate(torch, model, tokenizer, case, device, max_tokens, *, report_prompt=True):
    start = time.perf_counter()
    inputs = tokenizer(case.prompt, return_tensors="pt", truncation=False, verbose=False).to(device)
    sync(torch, device)
    tokenization_and_transfer_s = time.perf_counter() - start
    start = time.perf_counter()
    with torch.inference_mode():
        result = model.generate(
            **inputs, max_new_tokens=max_tokens, do_sample=False, num_beams=1,
            use_cache=True, return_dict_in_generate=True, output_logits=True,
        )
    sync(torch, device)
    elapsed = time.perf_counter() - start
    stats = memory(torch)
    if result.sequences.device.type != device:
        raise RuntimeError("Generation output was placed on a different device.")
    raw = torch.stack(result.logits).float().cpu()
    new_ids = result.sequences[0, 1:].tolist()  # Excludes decoder start; includes EOS if emitted.
    decoded = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
    has_nan = torch.isnan(raw).any().item()
    has_inf = torch.isinf(raw).any().item()
    top_logits = []
    if not (has_nan or has_inf):
        values, ids = raw[0, 0].topk(5)
        top_logits = [{"id": token, "logit": score} for token, score in zip(ids.tolist(), values.tolist())]
    words = re.findall(r"\w+|[^\w\s]", decoded.lower())
    repetitive = len(words) >= 8 and len(set(words)) <= len(words) / 4
    entry = {
        "case": case.name, "device": str(result.sequences.device), "inference_s": elapsed,
        "tokenization_and_transfer_s": tokenization_and_transfer_s,
        "input_tokens": inputs.input_ids.shape[-1], "output_tokens": len(new_ids),
        "generated_ids": new_ids, "text": decoded,
        "text_with_special_tokens": tokenizer.decode(new_ids, skip_special_tokens=False),
        "expected": case.expected,
        "contains_expected": bool(re.search(r"\b" + re.escape(case.expected) + r"\b", decoded, re.I))
        if case.expected else None,
        "has_nan": has_nan, "has_infinite_logits": has_inf, "empty_text": not decoded,
        "repetitive_text": repetitive,
        "ended_with_eos": bool(new_ids and new_ids[-1] == tokenizer.eos_token_id),
        "first_step_top_logits": top_logits, "memory": stats,
    }
    if report_prompt:
        entry["prompt"] = case.prompt
    return entry


def check_entry(entry):
    if entry["has_nan"] or entry["has_infinite_logits"] or entry["empty_text"]:
        raise RuntimeError(f"Abnormal generation on {entry['case']}. See the recorded output.")


def release(torch):
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.synchronize()
        torch.mps.empty_cache()
    return memory(torch, host=True)


def ensure_host_headroom(sample):
    free_percent = sample["host"]["memory_pressure_free_percent"]
    if free_percent is not None and free_percent < 15:
        raise RuntimeError(f"Memory pressure free percentage is {free_percent}%. Stopping the memory probe.")


def run(torch, args, report):
    loaded = []
    try:
        for name in args.models:
            repo, revision = MODELS[name]
            precision = (args.generator_dtype or args.dtype) if name != "t5-large" else args.dtype
            item = {"name": name, "repo": repo, "revision": revision,
                    "requested_precision": precision, "status": "loading", "rows": []}
            report["models"].append(item)
            item["before_load"] = memory(torch, host=True)
            flush_json(args.output, report)
            if args.mode in ("stress", "coresident"):
                ensure_host_headroom(item["before_load"])
            model, tokenizer = load(torch, name, args.device, precision, item)
            loaded.append((model, tokenizer, item))
            del model, tokenizer
            if args.mode != "coresident":
                run_loaded(torch, args, report, *loaded.pop())
                item["after_release"] = release(torch)
                flush_json(args.output, report)
        if args.mode == "coresident":
            report["both_loaded"] = memory(torch, host=True)
            ensure_host_headroom(report["both_loaded"])
            for model, tokenizer, item in loaded:
                run_loaded(torch, args, report, model, tokenizer, item)
            del model, tokenizer
            report["after_both_inferred"] = memory(torch, host=True)
    finally:
        loaded.clear()
        report["after_release"] = release(torch)


def run_loaded(torch, args, report, model, tokenizer, item):
    is_base = item["name"] == "t5-large"
    if is_base and args.mode in ("sequential", "coresident"):
        from adaptive_rag_extension.classifier import score_batch

        question = SHORT[0][0]
        sync(torch, args.device)
        start = time.perf_counter()
        score, diagnostics = next(score_batch(model, tokenizer, [question], args.device))
        sync(torch, args.device)
        item["classifier_path_probe"] = {
            "checkpoint_role": "pretrained weights only; routing score sanity check",
            "question": question,
            "inference_s": time.perf_counter() - start,
            "score": score,
            "diagnostics": diagnostics,
            "memory": memory(torch),
        }
    cases = short_cases(is_base)
    if args.mode == "suite":
        cases = [cases[0]] + cases + [long_case(tokenizer, is_base, n) for n in (512, 1024)]
    elif args.mode == "compare":
        indices = (0, 1) if is_base else (0, 1, 3, 8)
        cases = [cases[index] for index in indices]
    else:
        cases = cases[:1]

    for index, case in enumerate(cases):
        row = generate(torch, model, tokenizer, case, args.device, args.max_new_tokens)
        row["stage"] = "smoke" if index == 0 else "expanded"
        item["rows"].append(row)
        flush_json(args.output, report)
        check_entry(row)

    if args.mode == "stress":
        case = long_case(tokenizer, is_base, 1024)
        item["stress_prompt"] = case.prompt
        item["stress"] = []
        start = time.perf_counter()
        while time.perf_counter() - start < args.stress_seconds:
            row = generate(torch, model, tokenizer, case, args.device, args.max_new_tokens, report_prompt=False)
            row["elapsed_s"] = time.perf_counter() - start
            if len(item["stress"]) % 10 == 0:
                row["sample"] = memory(torch, host=True)
            item["stress"].append(row)
            flush_json(args.output, report)
            check_entry(row)
            if "sample" in row:
                ensure_host_headroom(row["sample"])
        item["stress_elapsed_s"] = time.perf_counter() - start
        item["stress_median_inference_s"] = statistics.median(row["inference_s"] for row in item["stress"])
        item["after_stress"] = memory(torch, host=True)
    item["status"] = "pass"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("models", nargs="+", choices=tuple(MODELS))
    parser.add_argument("--mode", choices=("fetch", "smoke", "suite", "compare", "sequential", "coresident", "stress"),
                        default="suite")
    parser.add_argument("--device", choices=("mps", "cpu"), default="mps")
    parser.add_argument("--dtype", choices=("fp16", "bf16", "fp32"), default="fp16")
    parser.add_argument("--generator-dtype", choices=("fp16", "bf16", "fp32"),
                        help="Override precision for FLAN-T5 in a two-model memory probe.")
    parser.add_argument("--output", help="Output JSON for an inference run.")
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument("--stress-seconds", type=int, default=300)
    args = parser.parse_args()
    if args.mode == "fetch":
        from huggingface_hub import snapshot_download

        for name in args.models:
            repo, revision = MODELS[name]
            print(snapshot_download(repo, revision=revision, token=False,
                                    allow_patterns=MODEL_FILES, max_workers=4), flush=True)
        return

    if not args.output:
        parser.error("--output is required for inference")
    if args.max_new_tokens < 1 or args.stress_seconds < 1:
        parser.error("limits must be positive")
    if args.mode in ("sequential", "coresident") and len(args.models) != 2:
        parser.error("memory modes require exactly two models")
    if args.generator_dtype and args.mode not in ("sequential", "coresident"):
        parser.error("--generator-dtype is only used for two-model memory probes")
    require_strict_mps_settings()
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch

    report = {
        "started_at": now(), "runtime": runtime(), "mode": args.mode,
        "requested_models": args.models, "device": args.device, "precision": args.dtype,
        "generator_precision_override": args.generator_dtype,
        "batch_size": 1, "max_new_tokens": args.max_new_tokens,
        "target_stress_s": args.stress_seconds if args.mode == "stress" else None,
        "mps_cpu_fallback": "disabled", "status": "running", "models": [],
    }
    flush_json(args.output, report)
    try:
        if args.device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS is unavailable.")
        run(torch, args, report)
        report["status"] = "pass"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        for item in report["models"]:
            if item["status"] in ("loading", "loaded"):
                item["status"] = "failed"
        raise
    finally:
        report["finished_at"] = now()
        flush_json(args.output, report)


if __name__ == "__main__":
    main()
