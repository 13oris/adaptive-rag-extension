# Budget-constrained strategy selection results

**The proposed B+C policy met the FLAN-T5-XL budget but did not improve exact match over the
validation-selected mixture.** B+C achieved **34.17% EM at 0.937 steps/query**. The
mixture achieved **34.83% EM at 1.000 steps/query** and assigned all questions to
single-step because that vertex maximized validation EM at this cap.

## Main test

| FLAN-T5-XL policy | Validation steps | Test steps | EM (%) | F1 (%) | Accuracy (%) |
| --- | ---: | ---: | ---: | ---: | ---: |
| B+C · per-arm EM + predicted cost | 0.936 | 0.937 | 34.17 | 43.51 | 38.07 |
| Validation-optimal mixture, B weight 1 | 1.000 | 1.000 | 34.83 | 44.32 | 38.87 |
| Calibrated complexity posterior + common cost | 0.911 | 0.927 | 33.27 | 42.72 | 37.43 |
| MBA-style reward ridge | 0.973 | 0.956 | 32.83 | 41.86 | 36.70 |
| New clean complexity argmax, unconstrained | — | 2.133 | 37.37 | 47.28 | 42.30 |
| Historical Adaptive-RAG, paper Table 1 | — | 2.17 | 37.17 | 46.94 | 42.10 |
| Hindsight EM oracle, cap 1.0 | — | 0.554 | 45.97 | 50.22 | 46.60 |

The historical row has no paired decisions. The clean model was newly fitted on development
questions. The oracle can inspect correct answers retrospectively, so its scores are an upper
bound for EM routing under the cap. Oracle F1 and accuracy are the values of its EM-optimal
choices, not F1 or accuracy upper bounds.

## Paired uncertainty

| XL test contrast, B+C minus comparator | Δ EM (pp) | Paired 95% CI (pp) | p |
| --- | ---: | ---: | ---: |
| Validation-optimal mixture | −0.67 | [−1.03, −0.30] | 0.0022, Holm |
| Calibrated complexity posterior | +0.90 | [+0.17, +1.63] | 0.0178, Holm |
| MBA-style reward ridge | +1.33 | [+0.40, +2.30] | 0.0064, secondary unadjusted |

B+C also lost 0.81 F1 points versus the optimal mixture, with 95% CI [−1.20, −0.43].
Its EM improvement over the posterior model used 0.010 more steps/query; the paired step
CI was [−0.019, +0.038]. The improvement over MBA-style regression used 0.018 fewer steps
on average, with step CI [−0.059, +0.020]. The XL primary hypothesis requires a positive
improvement over the prespecified comparators. The mixture contrast does not support it.

At the Validation-selected XL operating point, B+C routed 188 of 3,000 questions to A
and the rest to B. It selected C zero times, and the constant-average-C-cost ablation
produced the same predictions. Relative to all B, the routed subset saved 188 steps and
lost 20 exact matches net. A descriptive interpolation at 1.0 realized steps gives
34.64% EM for B+C versus 34.83% for all B; it is not a newly selected policy.

## Other budgets and models

XL B+C was above the optimized mixture at caps 0.5, 1.5, 2 and 3, and below it at 1 and 5.
At cap 0.5 it achieved 27.37% EM using 0.492 steps versus the mixture’s 24.85% at 0.500.
At caps 1.5 and 2 it achieved 36.50% and 37.57% at realized costs of 1.247 and 1.670 steps.
These are descriptive secondary operating points. XL B+C met every requested cap.

| Generator, requested cap 1.0 | B+C EM (%) / steps | Fixed mixture EM (%) / steps | Posterior EM (%) / steps | MBA-style EM (%) / steps |
| --- | ---: | ---: | ---: | ---: |
| FLAN-T5-XL | 34.17 / 0.937 | 34.83 / 1.000 | 33.27 / 0.927 | 32.83 / 0.956 |
| FLAN-T5-XXL | 36.60 / 0.964 | 37.87 / 1.000 | 35.07 / 0.884 | 35.57 / 0.974 |
| GPT-3.5-Turbo-Instruct | 37.77 / 0.583 | 36.58 / 0.970 | 36.33 / 0.772 | 38.10 / 0.929 |

The dev partition had 2,400 train and 598 validation questions; two overlapping MuSiQue
dev questions were excluded. The three models each use all 3,000 held-out questions and
the same cache, with independent estimators. The final run evaluated 90 policies per
model and budgeted hindsight bounds. Unit tests, smoke, pilot, full validation,
separate text-only routing and full frozen test scoring were executed locally on CPU.
One predictor seed was used.

## Research interpretation

Question-level prediction improved on the posterior and offline reward controls for the primary
model and cap. The lowest-cost correct oracle demonstrates substantial allocation headroom.
The hypothesis that this implementation beats a strong query-independent policy at 1.0 steps is
not supported. The query-level C cost head did not change the primary policy. A defensible
contribution is the controlled comparison of label compression and direct supervision under
one fixed replay protocol, including the observed failure at the prespecified operating point.

[Comparison tables](../results/tables/strategy_study/metrics.csv) ·
[Paired bootstrap](../results/tables/strategy_study/bootstrap.csv) ·
[Budget curve](../results/figures/strategy_study/budget_vs_em.pdf) ·
[Error analysis](error_analysis.md) · [Limitations](limitations.md).

The optimized XL mixture degenerates to B. As a separate, post-primary sensitivity check,
the A/C boundary vertex was calculated from the frozen validation C cost. Its weights are
79.07% A and 20.93% C. The expected test result was 19.92% EM at 0.982 steps. A fixed hash
draw achieved 20.20% EM at 1.046 steps, exceeding the cap. This is a deliberately constrained
random allocation and does not replace the stronger optimized mixture in the primary test.
[Random allocation sensitivity](../results/tables/strategy_study/random_ac_sensitivity.csv).
