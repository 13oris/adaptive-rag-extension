# Reproducibility

The source specification was found in the sibling 2026-12-08 research-planning chat and
copied verbatim into `research/work/`. Implementation follows the experiment protocol, with
the already verified gzip replay used as its ingestion and scoring boundary. No LLM output
was regenerated or altered in the CPU study.

## Execute

Use Python 3.12, prepare the replay with Notebook 01 or the original README commands, and
install the experiment dependencies with `python -m pip install -r requirements/strategy.txt`.
Run from the repository root.

~~~
python -m unittest discover -s tests -v
python scripts/run_strategy_study.py fit --stage smoke --output results/raw/strategy_study/smoke
python scripts/run_strategy_study.py fit --stage pilot --output results/raw/strategy_study/pilot
python scripts/run_strategy_study.py fit
python scripts/run_strategy_study.py route
python scripts/run_strategy_study.py score
python scripts/study_matched_cost.py
~~~

- Fit reads test question text only through the metadata projection for leakage detection. Train
  and validation are subsets of the released `dev_500`; outcome loading filters by the explicit
  roster before allowing any metric fields into training. TF-IDF, feature normalization and
  heads fit on train. Validation handles hyperparameters, temperature, lambda and mixture.
- Question split uses NFKC, casefold, punctuation and whitespace normalization across datasets,
  raw IDs, and reviewed character 3–5 gram cosine candidates. Candidate decisions are locked
  in `configs/near_duplicate_review.json`. Two MuSiQue dev rows were removed for test overlap;
  all 3,000 official test questions were retained per model.
- `lock.json` seals code, input, split and estimator hashes with model hyperparameters, validation
  scores, thresholds, seed, package versions, and the exact policy bank. `route` verifies those
  inputs and produces Parquet decisions using only question text. `score` requires their checksum,
  then joins outcomes. The test timestamp is in `experiment_manifest.json`.
- The first Ridge implementation performed separate solves per weight and was stopped during
  dev-only validation for efficiency. The final implementation solves the centered Ridge dual
  system once and composes coefficients for each reward target `EM − λ steps` by linearity. A
  regression test checks agreement with independently fitted Ridge for multiple weights.
- Report and figures are generated from the actual result records. The repository excludes raw
  data, local estimators and per-query Parquet files; the frozen manifest and aggregate
  CSVs are included. The program only reads the original published replay data. Readable
  failure case examples are exported separately.

[Experiment manifest](../results/tables/strategy_study/experiment_manifest.json) ·
[Full execution log](../results/logs/strategy_full.log).

Selector overhead on the Apple Silicon CPU was 1.26 ms p50 and 1.53 ms p95 for B+C.
These are batch-1 routing measurements only. The question-independent mixture and Always-B
have zero model work by definition. [Timing table](../results/tables/strategy_study/selector_timing.csv).

## Frozen diagnostic tables

After `score`, run `python scripts/study_frozen_diagnostics.py` against the same local
run directory. The script verifies the frozen forecast and estimator hashes. It uses
the development validation predictions for gain-bin boundaries and exports held-out
error patterns, pairwise rescue and harm, confidence discrimination and C-step MAE.
These diagnostics do not change the frozen decisions or the primary hypothesis tests.
[Diagnostic manifest](../results/tables/strategy_study/diagnostics_manifest.json).

The original full CPU run used local code commit
`f214daa3ce8b44c483ebdb886c287702713b0723`. The experiment manifest keeps that
run-time identifier. The same study code is present in the published history at
`573f714`, where the local implementation was applied to the GitHub baseline.
