# Baseline reproduction

All nine fixed-policy test macro F1 values agree with paper Table 1 at its displayed precision.
Each macro mean weights six datasets equally, with 500 questions scored per dataset.

| Model | Policy | EM (%) | F1 (%) | Accuracy (%) | Mean steps |
| --- | --- | ---: | ---: | ---: | ---: |
| FLAN-T5-XL | A | 14.87 | 21.12 | 15.97 | 0.00 |
| FLAN-T5-XL | B | 34.83 | 44.31 | 38.87 | 1.00 |
| FLAN-T5-XL | C | 39.00 | 48.85 | 43.70 | 4.69 |
| FLAN-T5-XXL | A | 17.83 | 25.14 | 19.33 | 0.00 |
| FLAN-T5-XXL | B | 37.87 | 47.63 | 41.90 | 1.00 |
| FLAN-T5-XXL | C | 40.13 | 50.09 | 45.20 | 2.13 |
| GPT-3.5-Turbo-Instruct | A | 35.77 | 48.56 | 44.27 | 0.00 |
| GPT-3.5-Turbo-Instruct | B | 34.73 | 46.99 | 45.27 | 1.00 |
| GPT-3.5-Turbo-Instruct | C | 38.13 | 50.87 | 49.70 | 2.81 |

- **Quality and steps.** 251 of 252 fixed-policy EM/F1/Acc/Step cells match the per-dataset and
  macro tables at published precision. The exception is XL/B 2Wiki F1, 47.925 versus 47.90.
  The release evaluator JSON reports 0.479, consistent with rounding to three decimals
  before conversion to percent. The CSV retains the higher-precision replay score.
- **MuSiQue.** Released spans alone yielded up to 2.10 points less F1 and 6.00 points less
  accuracy. The upstream MuSiQue alias map looks up the last component ID and filters aliases
  by occurrence in the original contexts. Applying that rule to the released contexts recovered
  every test EM/F1/Acc cell. The official raw ZIP still returned a Drive quota error.
- **Relative time.** 41 of 63 fixed-policy cells differ at displayed precision. For XL/MuSiQue
  the release has 95,108 s (A), 94,850 s (B) and 408,272 s (C). A and C ratios are 1.003
  and 4.304 versus the paper’s 0.11 and 7.58. The release lacks per-query logs and the exact
  paper timing run and cache metadata. The original paper used 80 GB A100s.
- **Adaptive-RAG.** All 105 adaptive comparison cells are blank. Historical classifier choices
  are required to join released strategy answers, and paper-equivalent adaptive latency needs
  timing from the original complete runs. Independent classifier checkpoints can be replayed
  without being attributed to the historical model.

[Paper comparison](../results/tables/paper_comparison.csv) · [Split-level metrics](../results/tables/baseline_metrics.csv) ·
[Macro F1 plot](../results/figures/baseline_f1.png) · [Execution log](../results/logs/local_reproduction.log).
