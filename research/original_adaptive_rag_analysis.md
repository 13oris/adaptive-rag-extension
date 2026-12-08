# Original Adaptive-RAG research and release

Jeong, Baek, Cho, Hwang and Park, *Adaptive-RAG: Learning to Adapt Retrieval-Augmented Large
Language Models through Question Complexity*, NAACL 2024. The reviewed and replayed upstream
commit is `0c88670af8707667eb5c1163151bb5ce61b14acb`. The [source manifest](../data/manifests/sources.json)
records the paper, archive, base config, prompt and evaluator checksums. [Paper v2](https://arxiv.org/abs/2403.14403v2) ·
[Pinned repository](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb).

## Generators and strategy configuration

| Paper model | Code identifier | Configured revision | B top-k | C top-k |
| --- | --- | --- | ---: | ---: |
| FLAN-T5-XL (3B) | `google/flan-t5-xl` | `main` in standard serving branch | 15 | 6 |
| FLAN-T5-XXL (11B) | `google/flan-t5-xxl` | `main` in standard serving branch | 15 | 6 |
| GPT-3.5-Turbo-Instruct | `gpt-3.5-turbo-instruct` | No dated snapshot | 6 | 3 |

The exact historical Hugging Face weights and tokenizer commits were not recorded; the standard
server loads `main` and the optional BF16 branch uses default revision resolution. GPT uses the
OpenAI Completion API, with a GPT-2 tokenizer for prompt-length estimation.

- A (`nor_qa`) answers directly, B (`oner_qa`) issues one BM25 query with the original question,
  and C (`ircot_qa`) interleaves BM25 retrieval and sentence generation before final QA. C’s
  exit controller terminates on answer extraction or its configured limits. Counting steps
  uses 0 for A, 1 for B, and one plus the number of `Exit? No.` lines for C.
- Release runs use prompt set 1. A uses no-context QA demonstrations. B/C use demonstrations
  with gold context and one distractor. FLAN uses direct final QA in A/B/C; GPT uses CoT final
  QA in all three. C separately uses contextual CoT examples to generate reasoning. See the archived Jsonnet and the checksummed `prompts/`
  files (`*_qa_flan_t5.txt`, `*_qa_codex.txt`). The alignment audit records the exact instantiated
  config path and checksum for each released run.
- Standard FLAN configs use a 6,000-token prompt budget and `max_length=200` passed as
  `max_new_tokens`, greedy decoding and one returned sequence. Server defaults include minimum
  length 1, temperature 1, top-k 50 and top-p 1. GPT defaults are temperature 0, max 300 output
  tokens, top-p 1, zero presence/frequency penalties, one output, `best_of=1`, newline stop and
  no returned log probabilities. [FLAN server](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/llm_server/serve.py) ·
  [GPT generator](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/commaqa/models/gpt3generator.py).
- BM25 uses Elasticsearch 7.10.2 and Python client 7.9.1. The upstream README expects
  21,015,324 DPR Wikipedia passages for single-hop QA and indexes of 5,233,329 HotpotQA,
  430,225 2WikiMultiHopQA and 139,416 MuSiQue documents from the IRCoT preprocessing.
  Live corpus/index construction was unnecessary for replay. [Upstream setup](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb#prepare-retriever-server).

## Datasets and release cohorts

| Dataset | Released dev | Released test | Binary train pool | ID convention |
| --- | ---: | ---: | ---: | --- |
| SQuAD v1.1 | 500 | 500 | 78,713 | `single_squad_<source-split>_<row>` |
| Natural Questions | 500 | 500 | 58,110 | `single_nq_<source-split>_<row>` |
| TriviaQA | 500 | 500 | 78,785 | `single_trivia_<source-split>_<row>` |
| MuSiQue-Ans | 500 | 500 | 19,938 | Hop chain and component IDs, e.g. `2hop__511176_22458` |
| HotpotQA | 500 | 500 | 90,447 | Source `_id` string |
| 2WikiMultiHopQA | 500 | 500 | 167,454 | Source `_id` string |

`dev_500` and `test` are Adaptive-RAG release cohorts. They are disjoint by question ID and
normalized exact question text within dataset. A raw ID containing `dev` can appear in release
`test`. The sampled binary classifier pool has 400 questions per dataset. `predict.json`
contains all 3,000 test questions as unlabeled classifier inputs.

## Classifier and evaluation

T5-Large (`t5-large`) is fine-tuned separately for each generator on outcome-derived silver
labels and dataset-level B/C labels. It reads the stripped question, tokenized to up to 384
tokens, and selects among first decoder scores for A/B/C. Public training scripts sweep
15–35 epochs, batch 32 and learning rate `3e-5`; the paper describes AdamW and validation-based
selection. The code includes an example path for a 25-epoch XL-associated classifier. The fitted
historical weights, learned predictions and final checkpoint choices for every model are
unavailable. [Training scripts](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb/classifier/run).

`evaluate_final_acc.py` uses SQuAD EM/F1 with text repair and normalized substring accuracy for
the three single-hop datasets. The official HotpotQA and 2Wiki answer metrics additionally
treat yes/no/noanswer as special cases and yield precision and recall. 2Wiki uses entity aliases
and demonyms. MuSiQue uses maximum per-answer scoring over aliases. Time is relative to
single-step in the paper; released timing files store aggregate run duration.
[Final evaluator](https://github.com/starsuzi/Adaptive-RAG/blob/0c88670af8707667eb5c1163151bb5ce61b14acb/evaluate_final_acc.py).

[Paper table references](paper_tables.tsv) transcribe Tables 1, 2, 7 and 8. Reported historical
Adaptive-RAG macro F1 is 46.94/48.62/50.91 for XL/XXL/GPT. The paper used 80 GB A100s and a
single run. The upstream README specifies Python 3.8, PyTorch 1.13.1+cu117, Transformers commit
`8637316e5e94ba0a2493e5df7846f2f23f46eaef`, Accelerate 0.15.0 and Protobuf 3.19.0.
