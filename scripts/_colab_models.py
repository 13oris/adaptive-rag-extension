"""Pinned, explicit-device inference for the Colab experiments."""
from collections import Counter
from time import perf_counter

from _local_m3 import MODELS, memory, require_strict_mps_settings

import psutil
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, StoppingCriteria, StoppingCriteriaList

from _phase2_attention import block_encoder_attention
from adaptive_rag_extension.classifier import label_tokens


def use_device(device):
    if device not in ("cpu", "cuda", "mps"):
        raise ValueError(device)
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable. Select a GPU runtime.")
    if device == "mps":
        require_strict_mps_settings()
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but unavailable.")


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def memory_report(device):
    stats = {"rss_bytes": psutil.Process().memory_info().rss}
    if device == "cuda":
        free, total = torch.cuda.mem_get_info()
        stats.update(cuda_allocated_bytes=torch.cuda.memory_allocated(), cuda_reserved_bytes=torch.cuda.memory_reserved(),
                     cuda_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                     cuda_peak_reserved_bytes=torch.cuda.max_memory_reserved(), cuda_free_bytes=free, cuda_total_bytes=total)
    elif device == "mps":
        stats.update(memory(torch))
    return stats


def reset_peak(device):
    sync(device)
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()


def load(name, device, *, adapter=None, attention=None):
    use_device(device)
    is_classifier = name == "t5-large"
    precision = torch.float32 if is_classifier or device == "cpu" else torch.float16
    repo, revision = MODELS[name]
    options = {"revision": revision, "local_files_only": True, "token": False}
    start = perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(repo, use_fast=is_classifier, **options)
    tok_s = perf_counter() - start
    reset_peak(device)
    start = perf_counter()
    model = AutoModelForSeq2SeqLM.from_pretrained(
        repo, dtype=precision, device_map={"": device}, low_cpu_mem_usage=True,
        use_safetensors=True, attn_implementation="eager", **options,
    )
    if is_classifier:
        if adapter is None:
            raise ValueError("The frozen classifier adapter is required.")
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter, local_files_only=True,
                                          device_map={"": device}, torch_device=device)
    elif attention == "blocked":
        block_encoder_attention(model)
    model.eval()
    dtypes = Counter()
    for key, parameter in model.named_parameters():
        retained_fp32 = precision == torch.float16 and ".wo." in key and parameter.dtype == torch.float32
        if parameter.device.type != device or (parameter.dtype != precision and not retained_fp32):
            raise RuntimeError(f"Unexpected parameter placement for {key}: {parameter.device} {parameter.dtype}")
        dtypes[str(parameter.dtype)] += parameter.numel()
    sync(device)
    return model, tokenizer, {
        "base": repo, "revision": revision, "device": device, "parameter_dtypes": dict(dtypes),
        "cpu_fallback": "not_applicable" if device == "cpu" else "disabled",
        "tokenizer_load_s": tok_s, "model_load_s": perf_counter() - start, "memory": memory_report(device),
        "attention": attention, "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name() if device == "cuda" else None,
    }


def classify(model, tokenizer, device, rows, batch_size):
    ids, eos = label_tokens(tokenizer)
    if ids != [71, 272, 205] or eos != 1:
        raise ValueError("The Phase 3 label token contract changed.")
    for offset in range(0, len(rows), batch_size):
        batch = rows[offset:offset + batch_size]
        reset_peak(device)
        start = perf_counter()
        encoded = tokenizer([r["question"].strip() for r in batch], return_tensors="pt", padding=True,
                            truncation=True, max_length=384, pad_to_multiple_of=8).to(device)
        with torch.inference_mode():
            result = model.generate(**encoded, max_new_tokens=1, num_beams=1, do_sample=False,
                                    return_dict_in_generate=True, output_scores=True, output_logits=True)
            scores = result.scores[0][:, ids].float()
            logits = result.logits[0][:, ids].float()
            p = scores.softmax(-1)
            if not torch.isfinite(scores).all() or not torch.isfinite(logits).all():
                raise RuntimeError("Classifier returned nonfinite A/B/C scores.")
            if result.sequences.device.type != device or not torch.allclose(p.sum(-1), torch.ones_like(p[:, 0])):
                raise RuntimeError("Unexpected device or probability normalization.")
        raw, scores, probs, tokens = (value.cpu().tolist() for value in (logits, scores, p, result.sequences[:, 1]))
        sync(device)
        elapsed = perf_counter() - start
        samples = memory_report(device)
        for record, l, s, pr, token in zip(batch, raw, scores, probs, tokens, strict=True):
            yield {**{k: record[k] for k in ("dataset", "question_id")}, "raw_logits": l, "generation_scores": s,
                   "probabilities": dict(zip("ABC", pr)), "argmax": "ABC"[max(range(3), key=pr.__getitem__)],
                   "generated_token": token, "batch_size": len(batch), "batch_latency_s": elapsed,
                   "classification_s": elapsed if len(batch) == 1 else None, "memory": samples,
                   "device": device, "cpu_fallback": "not_applicable" if device == "cpu" else "disabled"}


class StopText(StoppingCriteria):
    def __init__(self, tokenizer, text):
        self.tokenizer, self.text = tokenizer, text

    def __call__(self, input_ids, scores, **kwargs):
        return self.text in self.tokenizer.decode(input_ids[0], skip_special_tokens=True)


def generate(model, tokenizer, device, prompt, *, max_input=None, max_length=200, min_length=1,
             do_sample=False, temperature=1.0, top_k=50, top_p=1.0, num_return_sequences=1,
             repetition_penalty=None, length_penalty=None, eos_text=None, keep_prompt=False):
    if num_return_sequences != 1 or not 0 < max_length <= 200:
        raise ValueError("Expected batch 1 and at most 200 new tokens.")
    before = memory_report(device)
    reset_peak(device)
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False, verbose=False)
    n = encoded.input_ids.shape[-1]
    if n > min(6000, max_input if max_input is not None else 6000):
        raise ValueError(f"Prompt of {n} tokens exceeds the frozen context budget.")
    encoded = encoded.to(device)
    options = {"max_new_tokens": max_length, "min_length": min_length, "do_sample": do_sample, "num_beams": 1,
               "num_return_sequences": 1, "return_dict_in_generate": True, "output_logits": True}
    if do_sample:
        options.update(temperature=temperature, top_k=top_k, top_p=top_p)
    if repetition_penalty is not None:
        options["repetition_penalty"] = repetition_penalty
    if length_penalty is not None:
        options["length_penalty"] = length_penalty
    if eos_text:
        options["stopping_criteria"] = StoppingCriteriaList([StopText(tokenizer, eos_text)])
    sync(device)
    start = perf_counter()
    with torch.inference_mode():
        result = model.generate(**encoded, **options)
    sync(device)
    seconds = perf_counter() - start
    peak = memory_report(device)
    if result.sequences.device.type != device or not torch.isfinite(torch.stack(result.logits)).all().item():
        raise RuntimeError("Generation produced non-finite logits or an output on an unexpected device.")
    ids = result.sequences[0, 1:].tolist()
    answer = tokenizer.decode(ids, skip_special_tokens=True)
    del result
    if device == "mps":
        torch.mps.empty_cache()
    return {"generated_texts": [prompt + answer if keep_prompt else answer], "generated_num_tokens": [len(ids)+1],
            "run_time_in_seconds": seconds, "input_tokens": n, "output_tokens": len(ids),
            "ended_with_eos": bool(ids and ids[-1] == tokenizer.eos_token_id), "token_ids": ids,
            "device": device, "cpu_fallback": "not_applicable" if device == "cpu" else "disabled",
            "memory_before": before, "sampled_peak_memory": peak, "memory_after": memory_report(device)}
