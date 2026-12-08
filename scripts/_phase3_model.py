"""Load and score the local T5-Large PEFT classifier."""
import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from _local_m3 import MODELS, require_strict_mps_settings
from _phase3 import MAX_INPUT, assert_generator_off
from adaptive_rag_extension.classifier import label_tokens

REPO, REVISION = MODELS["t5-large"]
PRECISIONS = {"fp32": torch.float32, "bf16": torch.bfloat16}


def load_classifier(precision, *, adapter=None, trainable=False):
    require_strict_mps_settings()
    assert_generator_off()
    if not torch.backends.mps.is_available():
        raise RuntimeError("MPS is required for Phase 3.")
    local = {"revision": REVISION, "local_files_only": True, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(REPO, use_fast=True, **local)
    model = AutoModelForSeq2SeqLM.from_pretrained(
        REPO, dtype=PRECISIONS[precision], device_map={"": "mps"}, low_cpu_mem_usage=True,
        use_safetensors=True, **local,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, is_trainable=trainable, local_files_only=True)
    elif trainable:
        model = get_peft_model(model, LoraConfig(
            task_type=TaskType.SEQ_2_SEQ_LM, r=8, lora_alpha=16, lora_dropout=0.05,
            target_modules=["q", "v"], bias="none",
        ))
    if any(parameter.device.type != "mps" for parameter in model.parameters()):
        raise RuntimeError("Classifier parameters are not fully on MPS.")
    labels, eos = label_tokens(tokenizer)
    torch.mps.synchronize()
    return model, tokenizer, labels, eos


def encode(tokenizer, questions):
    return tokenizer(
        [q.strip() for q in questions], padding=True, pad_to_multiple_of=8,
        max_length=MAX_INPUT, truncation=True, return_tensors="pt",
    ).to("mps")


def forward_scores(model, inputs, label_ids):
    start = torch.full(
        (inputs["input_ids"].shape[0], 1), model.config.decoder_start_token_id,
        dtype=torch.long, device="mps",
    )
    return model(**inputs, decoder_input_ids=start, use_cache=False).logits[:, 0, label_ids].float()


def as_probabilities(scores):
    probabilities = scores.float().softmax(dim=-1)
    if not torch.isfinite(probabilities).all().item() or not torch.isfinite(scores).all().item():
        raise RuntimeError("Non-finite classifier score or probability.")
    if not torch.allclose(probabilities.sum(dim=-1), torch.ones_like(probabilities[:, 0]), atol=1e-6, rtol=0):
        raise RuntimeError("Classifier probabilities do not sum to one.")
    return probabilities


def generation_scores(model, inputs, label_ids):
    generated = model.generate(
        **inputs, max_new_tokens=1, num_beams=1, do_sample=False,
        return_dict_in_generate=True, output_scores=True, output_logits=True,
    )
    return generated.scores[0][:, label_ids].float(), generated.logits[0][:, label_ids].float(), generated.sequences[:, 1]


def eval_predictions(model, tokenizer, label_ids, rows, batch_size=24):
    model.eval()
    scores = []
    with torch.inference_mode():
        for offset in range(0, len(rows), batch_size):
            inputs = encode(tokenizer, [row["question"] for row in rows[offset:offset + batch_size]])
            logits = forward_scores(model, inputs, label_ids)
            as_probabilities(logits)
            scores.extend(logits.cpu().tolist())
            if (offset // batch_size + 1) % 4 == 0:
                torch.mps.empty_cache()
    return scores
