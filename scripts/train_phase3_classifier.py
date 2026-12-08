#!/usr/bin/env python3
"""Train the locked MuSiQue-compatible Adaptive-RAG T5-Large LoRA classifier."""
import argparse
from collections import Counter
from itertools import islice
import json
import math
from pathlib import Path
import random
from statistics import mean
from time import perf_counter

from _local_m3 import command, flush_json, memory, now, runtime
from _phase2 import read_jsonl, sha256
from _phase3 import LABELS, MAX_INPUT, SEED, SPLITS, WORK, assert_generator_off

import torch
from sklearn.metrics import accuracy_score, f1_score, log_loss
from transformers import get_linear_schedule_with_warmup

from _phase3_model import REPO, REVISION, encode, eval_predictions, load_classifier


def batches(rows, size):
    return [rows[i:i + size] for i in range(0, len(rows), size)]


def training_memory():
    sample = memory(torch, host=True)
    pressure = command("/usr/sbin/sysctl", "-n", "kern.memorystatus_vm_pressure_level")
    sample["host"]["memory_pressure_level"] = int(pressure["stdout"]) if pressure["exit_code"] == 0 else None
    return sample


def check_memory(sample, initial_swap):
    host = sample["host"]
    swap_growth = host.get("swap_used_bytes", initial_swap) - initial_swap
    if host["memory_pressure_level"] == 4 or (
        host["memory_pressure_level"] == 2 and swap_growth > 4 * 2**30
    ):
        raise RuntimeError(f"Memory guard stopped training. Host snapshot: {host}")


def loss_for(model, tokenizer, labels, batch):
    inputs = encode(tokenizer, [row["question"] for row in batch])
    targets = torch.tensor([labels[row["label"]] for row in batch], dtype=torch.long, device="mps")
    return model(**inputs, labels=targets, use_cache=False).loss


def probe_loss(model, tokenizer, labels, rows):
    model.eval()
    with torch.inference_mode():
        return mean(loss_for(model, tokenizer, labels, batch).item() for batch in batches(rows, 8))


def validation_metrics(model, tokenizer, label_ids, rows):
    scores = torch.tensor(eval_predictions(model, tokenizer, label_ids, rows, batch_size=8), dtype=torch.float64)
    probabilities = scores.softmax(dim=1).numpy()
    gold = [LABELS.index(row["label"]) for row in rows]
    predicted = probabilities.argmax(axis=1)
    return {
        "rows": len(rows), "accuracy": accuracy_score(gold, predicted),
        "macro_f1": f1_score(gold, predicted, labels=[0, 1, 2], average="macro", zero_division=0),
        "nll": log_loss(gold, probabilities, labels=[0, 1, 2]),
    }


def update(model, tokenizer, labels, trainables, optimizer, scheduler, window, micro_batch):
    optimizer.zero_grad(set_to_none=True)
    detached = []
    for micro in batches(window, micro_batch):
        loss = loss_for(model, tokenizer, labels, micro)
        scale = len(micro) / len(window)
        (loss * scale).backward()
        detached.append(loss.detach() * scale)
    norm = torch.nn.utils.clip_grad_norm_(trainables, 1.0, error_if_nonfinite=True, foreach=False)
    optimizer.step()
    if scheduler:
        scheduler.step()
    torch.mps.synchronize()
    value = torch.stack(detached).sum().item()
    if not math.isfinite(value):
        raise RuntimeError("Encountered a non-finite training loss.")
    return value, norm.item()


def save_adapter(model, tokenizer, directory):
    directory.mkdir(parents=True, exist_ok=False)
    model.save_pretrained(directory, safe_serialization=True, save_embedding_layers=False)
    tokenizer.save_pretrained(directory)
    return sha256(directory / "adapter_model.safetensors")


def train(args, report, handle):
    manifest = json.loads((SPLITS / "audit.json").read_text())
    requested_splits = ("train",) if args.pilot_updates else ("train", "validation")
    for name in requested_splits:
        if sha256(SPLITS / f"{name}.jsonl") != manifest["locked_split_sha256"][name]:
            raise ValueError(f"Locked split has changed: {name}")
    training = list(read_jsonl(SPLITS / "train.jsonl"))
    validation = [] if args.pilot_updates else list(read_jsonl(SPLITS / "validation.jsonl"))
    torch.manual_seed(SEED)
    torch.mps.manual_seed(SEED)
    assert_generator_off()
    initial_memory = training_memory()
    initial_swap = initial_memory["host"].get("swap_used_bytes", 0)
    start = perf_counter()
    model, tokenizer, label_ids, eos = load_classifier(args.precision, trainable=True)
    if args.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    trainables = [p for p in model.parameters() if p.requires_grad]
    labels = dict(zip(LABELS, ([label, eos] for label in label_ids), strict=True))
    counts = Counter()
    for parameter in model.parameters():
        counts[str(parameter.dtype)] += parameter.numel()
    report.update(
        label_ids=dict(zip(LABELS, label_ids, strict=True)), eos_id=eos,
        trainable_parameters=sum(p.numel() for p in trainables), parameter_counts_by_dtype=dict(counts),
        loaded_s=perf_counter() - start, train_rows=len(training), validation_rows=len(validation),
        before_load=initial_memory, after_load=training_memory(),
        locked_split_sha256={name: manifest["locked_split_sha256"][name] for name in requested_splits},
        max_train_input_tokens=max(len(x) for x in tokenizer(
            [r["question"].strip() for r in training], truncation=False, verbose=False,
        )["input_ids"]), epochs_completed=[],
    )
    if report["max_train_input_tokens"] > MAX_INPUT:
        raise ValueError("Implement original stride coverage before training on overflowing questions.")

    effective_batch = args.micro_batch * args.accumulate
    if args.pilot_updates and args.pilot_updates * effective_batch > len(training):
        raise ValueError("Pilot requests more rows than the train split.")
    optimizer = torch.optim.AdamW(trainables, lr=args.learning_rate, weight_decay=0.0, foreach=False)
    steps = args.epochs * math.ceil(len(training) / effective_batch)
    scheduler = None if args.pilot_updates else get_linear_schedule_with_warmup(optimizer, 0, steps)
    flush_json(args.output / "run.json", report)
    checkpoint_dir = WORK / "adapters" / args.adapter_run
    step, best, no_improvement = 0, None, 0
    pilot_probe, best_path = [], None
    start_train = perf_counter()
    for epoch in range(1, args.epochs + 1):
        order = training.copy()
        random.Random(SEED + epoch).shuffle(order)
        windows = batches(order, effective_batch)
        if args.pilot_updates:
            windows = list(islice(windows, args.pilot_updates))
            pilot_probe = order[:32]
            report["pilot_probe_before_loss"] = probe_loss(model, tokenizer, labels, pilot_probe)
        model.train()
        losses = []
        for window in windows:
            step += 1
            started = perf_counter()
            lr = optimizer.param_groups[0]["lr"]
            value, norm = update(model, tokenizer, labels, trainables, optimizer, scheduler, window, args.micro_batch)
            losses.append(value)
            entry = {
                "update": step, "epoch": epoch, "examples": len(window), "loss": value,
                "grad_norm_before_clip": norm, "learning_rate": lr, "seconds": perf_counter() - started,
            }
            if args.cache_every and (step % args.cache_every == 0 or window is windows[-1]):
                entry["mps_driver_before_cache_clear_bytes"] = torch.mps.driver_allocated_memory()
                torch.mps.empty_cache()
                entry["mps_driver_after_cache_clear_bytes"] = torch.mps.driver_allocated_memory()
            if step == 1 or step % args.telemetry_every == 0 or window is windows[-1]:
                entry["memory"] = training_memory()
                check_memory(entry["memory"], initial_swap)
            handle.write(json.dumps(entry, allow_nan=False) + "\n")
            handle.flush()
            if "memory" in entry:
                print(f"epoch={epoch} update={step} loss={value:.4f} time={entry['seconds']:.2f}s", flush=True)
        saved = checkpoint_dir / f"epoch-{epoch:02d}"
        epoch_report = {"epoch": epoch, "updates": len(windows), "examples": sum(map(len, windows)),
                        "mean_train_loss": mean(losses), "adapter": saved.name}
        if args.pilot_updates:
            epoch_report.update(pilot_probe_after_loss=probe_loss(model, tokenizer, labels, pilot_probe))
        else:
            epoch_report["validation"] = validation_metrics(model, tokenizer, label_ids, validation)
        epoch_report["adapter_sha256"] = save_adapter(model, tokenizer, saved)
        report["epochs_completed"].append(epoch_report)
        selection = epoch_report.get("validation")
        rank = (selection["macro_f1"], -selection["nll"]) if selection else (0, 0)
        if best is None or rank > best:
            best, best_path = rank, saved
            report.update(best_epoch=epoch, best_adapter=saved.name, best_adapter_sha256=epoch_report["adapter_sha256"])
            no_improvement = 0
        else:
            no_improvement += 1
        report.update(completed_updates=step, training_wall_s=perf_counter() - start_train)
        flush_json(args.output / "run.json", report)
        print(f"epoch {epoch} complete: {epoch_report}", flush=True)
        if no_improvement >= 2:
            break
    if args.pilot_updates:
        before_reload = eval_predictions(model, tokenizer, label_ids, pilot_probe[:8])
        del model, optimizer, trainables
        torch.mps.empty_cache()
        reloaded, tokenizer, label_ids, _ = load_classifier(args.precision, adapter=best_path)
        repeated = eval_predictions(reloaded, tokenizer, label_ids, pilot_probe[:8])
        maximum_diff = (torch.tensor(before_reload) - torch.tensor(repeated)).abs().max().item()
        report["pilot_reload"] = {"probe_rows": len(repeated), "max_label_logit_difference": maximum_diff}
        if maximum_diff > 1e-4:
            raise RuntimeError("Reloaded pilot adapter did not match the saved model.")
    report["final_memory"] = training_memory()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter-run", required=True)
    parser.add_argument("--precision", choices=("fp32", "bf16"), default="fp32")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--micro-batch", type=int, default=8)
    parser.add_argument("--accumulate", type=int, default=2)
    parser.add_argument("--pilot-updates", type=int, default=0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--telemetry-every", type=int, default=8)
    parser.add_argument("--cache-every", type=int, default=4,
                        help="Release unused MPS cached allocations every N updates (0 disables).")
    parser.add_argument("--gradient-checkpointing", action="store_true")
    args = parser.parse_args()
    if args.pilot_updates:
        args.epochs = 1
    if args.cache_every < 0 or min(args.epochs, args.micro_batch, args.accumulate, args.telemetry_every, args.learning_rate) <= 0:
        parser.error("Training settings must be positive")
    if Path(args.adapter_run).name != args.adapter_run or args.adapter_run in (".", ".."):
        parser.error("Use a single local name for --adapter-run")
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "started_at": now(), "status": "running", "runtime": runtime(),
        "device": "mps:0", "cpu_fallback": "disabled", "base_repo": REPO, "base_revision": REVISION,
        "peft": "LoRA r8 alpha16 dropout0.05 q/v", "locally_trained": True, "seed": SEED,
        "config": {**vars(args), "output": args.output.name}, "effective_batch": args.micro_batch * args.accumulate,
    }
    with (args.output / "updates.jsonl").open("x", encoding="utf-8") as handle:
        try:
            train(args, report, handle)
            report["status"] = "pass"
        except (Exception, KeyboardInterrupt) as error:
            report.update(status="failed", error=f"{type(error).__name__}: {error}")
            raise
        finally:
            report["finished_at"] = now()
            flush_json(args.output / "run.json", report)


if __name__ == "__main__":
    main()
