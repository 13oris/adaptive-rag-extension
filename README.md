# Adaptive-RAG extension

CPU reproduction of the fixed retrieval strategies using 54,000 official predictions across
three LLMs, six datasets and two splits. The nine fixed-policy test macro F1 scores match the
paper at its reported precision. Original adaptive routing requires the fitted T5-Large
classifier or the authors’ question-level decisions.

| Generator | A · no retrieval | B · single-step | C · multi-step |
| --- | ---: | ---: | ---: |
| FLAN-T5-XL | 21.12 | 44.31 | 48.85 |
| FLAN-T5-XXL | 25.14 | 47.63 | 50.09 |
| GPT-3.5-Turbo-Instruct | 48.56 | 46.99 | 50.87 |

See the [baseline report](reports/baseline_reproduction_report.md) and
[comparison CSV](results/tables/paper_comparison.csv) for EM, accuracy, steps and discrepancies.

## Reproduce locally

From the repository root, use Python 3.12+ and CPU.

~~~
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements/base.txt
python scripts/download_data.py --fetch-upstream
python scripts/inspect_data.py
python scripts/prepare_evaluation_gold.py --download-two-wiki
python scripts/build_cache.py
python scripts/reproduce_baselines.py
python -m unittest discover -s tests -v
~~~

The upstream checkout uses the immutable Git commit in the [source manifest](data/manifests/sources.json).
Download and cache building also accept an existing checkout via `--upstream /path/to/Adaptive-RAG`.
The raw 2Wiki ZIP is about 247 MiB and supplies the official aliases. If it is unavailable, skip its
preparation command and use the reported metric profile to identify span-only evaluation.

## Run in Colab

Create `MyDrive/adaptive-rag-extension` and place `adaptive-rag-extension.zip` there. In Colab,
use **File → Upload notebook** for the four files in `notebooks/` and run them in order using CPU.
Authorize Drive when asked. Notebook 01 unpacks the ZIP or clones a provided Git URL and immutable
extension commit. Notebooks 01 and 02 save replay, tables and plots to Drive. After a disconnect,
rerun with the same Drive folder. With Drive disabled, projects and outputs use temporary storage.

For Notebook 03, place a fine-tuned Transformers T5-Large checkpoint and tokenizer in
`MyDrive/adaptive-rag-extension/checkpoints/<llm>`. Start with an eight-question CPU run. Keep the
checkpoint, batch size, split, device and software versions consistent to resume the same run.
Select a GPU only if the CPU benchmark warrants it and your runtime supports it.

Convert authentic historical output with `python scripts/import_historical_routes.py input.json routes.jsonl.gz --llm <llm>`.
Then call `python scripts/reproduce_baselines.py --routes routes.jsonl.gz --routes-kind historical`.
Use `--routes-kind checkpoint` for independently trained weights. The supplied silver classifier
validation subsets were drawn from the QA test set and should be excluded from extension tuning.

## Outputs

The deterministic gzip JSON Lines replay uses `(dataset, split, question_id, llm, strategy)` as its
key. Raw archives and checkpoints are kept out of Git. The alignment audit gives all denominators,
missing fields, and classifier train/test overlap. The table `research/paper_tables.tsv` contains
independent reference values for Tables 1, 2, 7 and 8. [Research analysis](research/original_adaptive_rag_analysis.md) ·
[Experiment status](research/experiment_status.md) · [Coverage](results/tables/coverage.csv).


## Budget-constrained strategy selection

The follow-on CPU study uses the released caches and the frozen protocol in
`research/work/`. All three generators retain their original candidate answers.
FLAN-T5-XL, Exact Match and 1.0 retrieval-and-generate step per question define
the primary analysis. See [experimental results](reports/experimental_results.md),
[reproducibility](reports/reproducibility.md) and
[the budget curve](results/figures/strategy_study/budget_vs_em.pdf).
Notebooks 04–07 expose the analyses, and Notebook 08 prepares a separate reduced-corpus live pilot.
