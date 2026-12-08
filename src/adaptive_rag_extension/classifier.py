"""Reproduce the upstream first-token rule and retain teacher-forced diagnostics."""
import math

LABELS = "ABC"


def label_tokens(tokenizer):
    ids = [tokenizer(label, add_special_tokens=False).input_ids for label in LABELS]
    if any(len(sequence) != 1 for sequence in ids) or len({seq[0] for seq in ids}) != 3:
        raise ValueError(f"Expected three distinct one-token labels, got {ids}")
    eos = tokenizer.eos_token_id
    for label, sequence in zip(LABELS, ids, strict=True):
        if tokenizer(label).input_ids != [*sequence, eos]:
            raise ValueError(f"Unexpected EOS or label encoding for {label}")
    return [sequence[0] for sequence in ids], eos


def score_batch(model, tokenizer, questions, device):
    import torch
    from transformers import StoppingCriteriaList

    def first_step_complete(input_ids, scores, **kwargs):
        return input_ids.shape[1] >= 2

    label_ids, eos = label_tokens(tokenizer)
    inputs = tokenizer(
        [q.strip() for q in questions], return_tensors="pt", padding=True,
        truncation=True, max_length=min(384, tokenizer.model_max_length),
    ).to(device)
    with torch.inference_mode():
        generated = model.generate(
            **inputs, max_length=30, return_dict_in_generate=True, output_scores=True,
            stopping_criteria=StoppingCriteriaList([first_step_complete]),
        ).scores[0]
        if generated.shape != (len(questions), model.config.vocab_size):
            raise ValueError("Unexpected decoding shape; check checkpoint beam settings")
        scores = generated[:, label_ids].float()
        probabilities = scores.softmax(dim=-1)
        if not torch.isfinite(probabilities).all() or not torch.isfinite(scores).all():
            raise ValueError("Generation contains non-finite score for A/B/C")
        labels = torch.tensor([[token, eos] for token in label_ids], device=device)
        encoder = model.get_encoder()(**inputs)
        sequence_scores = []
        first_logits = None
        for label in labels:
            targets = label.unsqueeze(0).repeat(len(questions), 1)
            output = model(encoder_outputs=encoder, attention_mask=inputs.attention_mask, labels=targets)
            logits = output.logits.float()
            if first_logits is None:
                first_logits = logits[:, 0, label_ids]
            logprobs = logits.log_softmax(dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
            sequence_scores.append(logprobs.sum(dim=1))
        for i, probability in enumerate(probabilities.cpu().tolist()):
            seq = {label: value[i].item() for label, value in zip(LABELS, sequence_scores, strict=True)}
            if not all(math.isfinite(value) for value in seq.values()):
                raise ValueError("Non-finite teacher-forced sequence score")
            yield {
                "classifier_prediction": LABELS[int(torch.argmax(scores[i]))],
                **{f"classifier_probability_{label.lower()}": value for label, value in zip(LABELS, probability, strict=True)},
            }, {
                "upstream_generation_scores": dict(zip(LABELS, scores[i].cpu().tolist(), strict=True)),
                "raw_first_token_logits": dict(zip(LABELS, first_logits[i].cpu().tolist(), strict=True)),
                "label_plus_eos_log_likelihood": seq,
            }
