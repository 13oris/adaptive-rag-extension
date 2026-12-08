"""Loopback port of the pinned Adaptive-RAG FLAN-T5-XL generation endpoint."""
from contextlib import asynccontextmanager, contextmanager
import os
from threading import Event, Lock, Thread
from time import perf_counter

from fastapi import FastAPI, HTTPException

from _local_m3 import memory, require_strict_mps_settings

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

from benchmark_models import load
from _phase2_attention import block_encoder_attention

MAX_INPUT = 6000
GENERATION_LOCK = Lock()


class EOSReached(StoppingCriteria):
    def __init__(self, tokenizer, text):
        self.tokenizer = tokenizer
        self.text = text

    def __call__(self, input_ids, scores, **kwargs):
        return self.text in self.tokenizer.decode(input_ids[0], skip_special_tokens=True)


@asynccontextmanager
async def lifespan(app):
    require_strict_mps_settings()
    if not torch.backends.mps.is_available():
        raise RuntimeError("PyTorch MPS is required.")
    report = {}
    app.state.model, app.state.tokenizer = load(torch, "flan-t5-xl", "mps", "fp16", report)
    block_encoder_attention(app.state.model)
    app.state.load_report = report
    yield


app = FastAPI(lifespan=lifespan)


@app.get("/")
def index():
    return {
        "model_name": "flan-t5-xl", "device": "mps:0", "cpu_fallback": "disabled",
        "input_token_limit": MAX_INPUT, "encoder_attention": {"threshold": 1024, "block_size": 256},
        "load": app.state.load_report,
    }


@contextmanager
def sampled_peak():
    peak = {}
    done = Event()

    def sample():
        for key, value in memory(torch).items():
            peak[key] = max(peak.get(key, 0), value)

    def poll():
        while not done.wait(0.05):
            sample()

    sample()
    thread = Thread(target=poll, daemon=True)
    thread.start()
    try:
        yield peak
    finally:
        done.set()
        thread.join()
        sample()


@app.get("/generate/")
def generate(
    prompt: str,
    max_input: int | None = None,
    max_length: int = 200,
    min_length: int = 1,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 50,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    repetition_penalty: float | None = None,
    length_penalty: float | None = None,
    eos_text: str | None = None,
    keep_prompt: bool = False,
):
    if num_return_sequences != 1 or not 0 < max_length <= 200:
        raise HTTPException(422, "The local endpoint supports one sequence and 1–200 new tokens.")
    model = app.state.model
    tokenizer = app.state.tokenizer
    encoded = tokenizer(prompt, return_tensors="pt", truncation=False, verbose=False)
    input_tokens = encoded.input_ids.shape[-1]
    limit = min(MAX_INPUT, max_input) if max_input is not None else MAX_INPUT
    if input_tokens > limit:
        raise HTTPException(422, f"Input has {input_tokens} tokens, exceeding {limit}.")
    options = {"max_new_tokens": max_length, "min_length": min_length, "do_sample": do_sample,
               "num_beams": 1, "num_return_sequences": num_return_sequences,
               "return_dict_in_generate": True, "output_logits": True}
    if do_sample:
        options.update(temperature=temperature, top_k=top_k, top_p=top_p)
    if repetition_penalty is not None:
        options["repetition_penalty"] = repetition_penalty
    if length_penalty is not None:
        options["length_penalty"] = length_penalty
    if eos_text:
        options["stopping_criteria"] = StoppingCriteriaList([EOSReached(tokenizer, eos_text)])

    with GENERATION_LOCK, torch.inference_mode():
        encoded = encoded.to("mps")
        torch.mps.synchronize()
        before = memory(torch, host=True)
        print(f"MPS generate input_tokens={input_tokens} max_new_tokens={max_length}", flush=True)
        try:
            with sampled_peak() as peak:
                start = perf_counter()
                output = model.generate(**encoded, **options)
                torch.mps.synchronize()
                seconds = perf_counter() - start
        except (RuntimeError, NotImplementedError) as error:
            raise HTTPException(503, f"{type(error).__name__}: {error}") from error
        if not torch.isfinite(torch.stack(output.logits).float().cpu()).all().item():
            raise HTTPException(503, "Non-finite generation logits")
        text = tokenizer.decode(output.sequences[0], skip_special_tokens=True)
        new_ids = output.sequences[0, 1:].tolist()
        device = str(output.sequences.device)
        after = memory(torch, host=True)
        del output
        torch.mps.empty_cache()
        return {
            "generated_texts": [prompt + text if keep_prompt else text],
            "generated_num_tokens": [len(new_ids) + 1],  # Upstream includes decoder start.
            "run_time_in_seconds": seconds, "model_name": "flan-t5-xl",
            "input_tokens": input_tokens, "output_tokens": len(new_ids),
            "ended_with_eos": bool(new_ids and new_ids[-1] == tokenizer.eos_token_id),
            "device": device, "cpu_fallback": "disabled",
            "memory_before": before, "sampled_peak_memory": peak, "memory_after": after,
        }
