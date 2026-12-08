# Ablation study

Every budgeted variant selects its coefficient on development validation from the common grid.
Thus the study compares attainable validation-tuned operating points, and actual test costs
can differ between ablations. All methods use the same question-only word and character
TF-IDF and length/pattern inputs.

- The clean complexity argmax represents single-label routing. Its training target selects
  the first correct strategy in A→B→C, with an all-wrong hop fallback for target construction.
  In the historical comparator, the original classifier’s paper averages remain reference
  values without a reproduced question-level policy.
- Hard-class quality plus common cost versus calibrated posterior plus common cost measures
  distributional information within the same class-conditional outcome table. Raw versus
  calibrated posterior isolates validation temperature scaling. The symmetric variant
  replaces empirical QA loss with 0–1 complexity label loss. Class-conditional cost versions
  and the fixed weight 0.05 are also reported.
- Cost and target ablations compare direct EM with constant average C cost, a direct F1 head
  evaluated on the same EM endpoint, and the unconstrained direct EM argmax. The benefit of
  explicit per-query cost prediction is conditional on budget feasibility.
- MBA-style reward regression fits the same ridge design to observed `EM − λ steps` for every
  arm and grid weight, using linearity to share the exact solve. This implements the protocol’s
  full-information offline comparison. [MBA-RAG](https://aclanthology.org/2025.coling-main.218/).

[Ablation figure](../results/figures/strategy_study/ablation.pdf) ·
[Full ablation metrics and per-query budget cost](../results/tables/strategy_study/metrics.csv).

## FLAN-T5-XL at requested cap 1.0

| Variant | EM (%) | Realized steps |
| --- | ---: | ---: |
| B+C | 34.17 | 0.937 |
| B+C with mean C cost | 34.17 | 0.937 |
| Direct F1 target | 35.27 | 1.019 |
| Calibrated posterior + common cost | 33.27 | 0.927 |
| Raw posterior + common cost | 33.30 | 0.926 |
| Symmetric label loss + common cost | 32.03 | 0.892 |
| Hard class + common cost | 30.73 | 0.924 |
| Simple cost-sensitive class means | 28.70 | 0.561 |
| Direct MBA-style reward regression | 32.83 | 0.956 |
| Validation-optimal mixture | 34.83 | 1.000 |

The fitted temperature was 1.014. Test classifier NLL moved from 0.7510 to 0.7506 and
ECE from 0.0203 to 0.0235. Calibration did not improve the primary operating point’s
EM over raw posterior. The higher EM of the F1-target ablation exceeded the requested cap
by 0.019 steps, so it is not a feasible winner. Cost prediction for C had no primary effect
because both B+C variants selected A/B only. The difficulty of allocating C at a tight cap
is distinct from the fact that some questions are solvable only with C.
