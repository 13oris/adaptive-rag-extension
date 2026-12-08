# Data availability

The pinned release’s Git checkout provided all three archives. The pipeline checked SHA-256,
validated entry paths and sizes, and extracted into a temporary directory before staging the
data. The three archives total 62,733,266 compressed bytes and 280,130,260 unpacked bytes.

| Artifact | Status | Bytes / entries | Content |
| --- | --- | --- | --- |
| [predictions.tar.gz](https://raw.githubusercontent.com/starsuzi/Adaptive-RAG/0c88670af8707667eb5c1163151bb5ce61b14acb/predictions.tar.gz) | Verified | 22,596,794 / 1,212 | Per-QID prediction and gold JSON maps, chain TXT, run durations, evaluator JSON, instantiated Jsonnet |
| [processed_data.tar.gz](https://raw.githubusercontent.com/starsuzi/Adaptive-RAG/0c88670af8707667eb5c1163151bb5ce61b14acb/processed_data.tar.gz) | Verified | 19,890,027 / 19 | Twelve QA JSONL files with IDs, question text, gold spans and contexts |
| [data.tar.gz](https://raw.githubusercontent.com/starsuzi/Adaptive-RAG/0c88670af8707667eb5c1163151bb5ce61b14acb/data.tar.gz) | Verified | 20,246,445 / 29 | Classifier inputs and supervision arrays with IDs, dataset, question and label |
| [2Wiki data_ids.zip](https://www.dropbox.com/s/7ep3h8unu2njfxv/data_ids.zip?dl=1) | Downloaded, used two CRC-checked members | 259,216,602 / 12 | Raw dev and answer ID alias files aligned 500 test questions |
| [MuSiQue v1.0](https://drive.google.com/file/d/1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h/view?usp=sharing) | Drive quota page | — | Pinned alias map and released contexts enabled answer-score reconstruction |
| [HotpotQA raw dev](http://curtis.ml.cmu.edu/datasets/hotpot/hotpot_dev_distractor_v1.json) | DNS failure | — | Released spans reproduce test scores with the pinned evaluator |
| [Legacy processed-data ZIP](https://drive.google.com/file/d/1t2BjJtsejSIUZI54PKObMFG6_wMMG3bC/view?usp=sharing) | Deferred | — | Three required release archives obtained directly from Git |
| [Fitted classifier checkpoint](https://github.com/starsuzi/Adaptive-RAG/issues/16) | No public link found | — | Public supervision, inference questions and training scripts |

The release covers three generators, six datasets, two splits (`dev_500` and `test`), and
A/B/C. Each model/dataset/split group has 500 questions with all three aligned outputs.
There are 6,000 distinct composite QA questions and 54,000 scored strategy rows. No prediction
IDs were missing or extra, and every strategy gold map agreed with processed spans.
Stored multi-step counts on test matched the chain-derived counts.

Per-question steps are derived from the policy or the reasoning chain. Whole-run time is
measured by the original runner and retained in the run audit. Per-query latency, input
and output tokens, trained classifier decisions, logits and probabilities are unavailable and
represented by nulls. The `zero_single_multi_classification` files contain outcome-derived
supervision. The classifier `predict.json` has 3,000 test inputs with blank labels. Archived
official evaluator JSON provides an independent check and sometimes omits accuracy.

[Inventory](../results/tables/artifact_inventory.json) · [Coverage](../results/tables/coverage.csv) ·
[Alignment audit](../results/tables/alignment_audit.json).
