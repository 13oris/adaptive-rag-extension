# FLAN-T5-XL live generation pilot

Notebook 08 is prepared for an opt-in **reduced-corpus** pilot. No FLAN-T5-XL weight download,
live generation, managed Colab run, or GPU measurement was executed in this study. The completed
scientific experiment is offline replay of the official released answers.

| Validation mode | Available evidence |
| --- | --- |
| Offline replay | Official A/B/C answer cache and chain-derived step counts |
| Generation with original cached retrieval contexts | The release contains predictions, reasoning traces and retrieved titles. Complete tokenized prompts and passage texts for every route are unavailable. |
| Reduced-corpus retrieval with live generation | Notebook 08 indexes released development paragraphs, then uses the frozen XL policy on a hash-selected test sample. Corpus coverage and retrieval implementation differ from the original. |
| Full end-to-end retrieval | Deferred. Upstream uses four Elasticsearch indexes, with about 21.0M DPR Wikipedia passages and 5.8M documents across the multi-hop indexes. The replay environment did not build or benchmark these indexes, and a free Colab runtime supplies ephemeral storage and variable hardware. |

The pilot defaults to one prespecified question per dataset, builds BM25 from released dev
contexts, and uses upstream FLAN prompt files. Prompt packing is simplified, B uses top-15
retrieval, and C uses two top-6 rounds with generated reasoning followed by an answer call.
The decoder uses greedy generation up to 200 new tokens. The actual model download requires
an explicit immutable `google/flan-t5-xl` revision. The original historical revision is unknown.
CUDA uses FP16, CPU uses FP32, and batch size is one. This is a distinct test configuration.

The script warms up one A, B and C trajectory. It synchronizes CUDA around measured generation
and records selection, retrieval, generation, total latency, token counts, actual calls,
precision, hardware, package versions, corpus size and revision. The clean complexity classifier’s
CPU time is measured as a reference outside the proposed selector’s total. Run Notebook 05
first so that Notebook 08 can verify the frozen model, split and cache hashes. Start with the
six-query sample when a free runtime is available.

[Pinned upstream retrieval setup](https://github.com/starsuzi/Adaptive-RAG/tree/0c88670af8707667eb5c1163151bb5ce61b14acb#prepare-retriever-server) ·
[Google Colab FAQ](https://research.google.com/colaboratory/faq.html).
