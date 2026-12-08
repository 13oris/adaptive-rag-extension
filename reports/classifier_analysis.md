# Classifier analysis

Upstream T5-Large calls `generate`, takes `scores[0]` for A/B/C and normalizes those three
class scores before taking the argmax. Its file export records decision, target and dataset.
Public archives include supervision and unlabeled inputs. [Original inference](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run_classifier.py).

The extension validates distinct one-token encodings and expected EOS. The public T5-Large
tokenizer uses A=71, B=272, C=205, EOS=1. Conditional route probabilities use the same
first-token rule and are uncalibrated. Inference keeps the original 30-token generation
length setting and stops after collecting the first decoder step. Raw first-token logits and generation scores are
exported separately. An additional teacher-forced score sums full-vocabulary log probabilities
for the label plus EOS. Sequence scores can rank the classes differently.

A CPU smoke test used three synthetic inputs and a seeded random small T5 with the public
T5 tokenizer. It verified finite and normalized scores, matched generation and forward
first-token scores, and exported three rows. Resuming from existing batch files reproduced
the same route SHA-256. An initial non-contiguous label tensor error surfaced at batch sizes
above one and was fixed. [Smoke and resume log](../results/logs/classifier_verified.log).

| Generator | Classifier training rows | Train/test shared IDs or normalized text | Silver validation IDs in QA test |
| --- | ---: | ---: | ---: |
| FLAN-T5-XL | 3,692 | 0 | 1,350 / 1,350 |
| FLAN-T5-XXL | 3,809 | 0 | 1,415 / 1,415 |
| GPT-3.5-Turbo-Instruct | 3,817 | 0 | 1,431 / 1,431 |

The released silver validation rows carry outcomes derived from QA test samples. Use disjoint
training/development data for checkpoint selection or probability calibration in the extension.
All 3,000 released classifier inference questions joined exactly to the QA test cohort by
(dataset, question ID), including the stripped question text. The longest had 89 tokens with
the public tokenizer, below the upstream 384-token maximum.
Historical score extraction awaits a fitted task checkpoint. [Audit](../results/tables/alignment_audit.json).
