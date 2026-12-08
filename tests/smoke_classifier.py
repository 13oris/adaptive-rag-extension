"""Run the T5 scoring path with public tokenizer files and synthetic weights."""
import argparse
from pathlib import Path

from _fixtures import extension_imports  # noqa: F401
import torch
import transformers
from transformers import AutoTokenizer, T5Config, T5ForConditionalGeneration

from adaptive_rag_extension.classifier import label_tokens, score_batch
from adaptive_rag_extension.io import write_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.manual_seed(0)
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    config = T5Config(
        vocab_size=32128, d_model=32, d_ff=64, num_heads=2, num_layers=1,
        decoder_start_token_id=0, pad_token_id=0, eos_token_id=1,
    )
    model = T5ForConditionalGeneration(config).eval()
    questions = ["Synthetic question about a city?", "Another synthetic question?", "Where is the fixture?"]
    print(torch.__version__, transformers.__version__)
    print("Public T5 tokenizer A/B/C token IDs and EOS:", label_tokens(tokenizer))
    for route, stats in score_batch(model, tokenizer, questions, "cpu"):
        assert abs(sum(route["classifier_probability_" + label] for label in "abc") - 1) < 1e-6
        assert max(abs(stats["raw_first_token_logits"][label] - stats["upstream_generation_scores"][label])
                   for label in "ABC") < 1e-5
    print("Synthetic CPU scores finite. A/B/C probabilities sum to one. Generation and raw first-token scores agree.")
    model.save_pretrained(args.output / "model")
    tokenizer.save_pretrained(args.output / "model")
    write_rows(args.output / "data/processed/replay.jsonl.gz", [
        {"llm": "flan_t5_xl", "dataset": "synthetic", "split": "test", "question_id": str(i),
         "question": question, "strategy": "A"} for i, question in enumerate(questions)
    ])


if __name__ == "__main__":
    main()
