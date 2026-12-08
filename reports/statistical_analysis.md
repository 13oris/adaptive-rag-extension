# Statistical analysis

The primary endpoint is FLAN-T5-XL macro exact match at a requested average budget of
1.0 retrieval-and-generate steps/query. The two prespecified primary comparisons are
B+C against the fixed mixture and B+C against the calibrated posterior comparator.
MBA-style reward regression, fixed B and clean argmax are paired secondary comparisons.

For an arm A at query i, EM is the released scorer’s exact-match indicator, F1 is answer-token
overlap F1 and Accuracy is the scorer’s normalized answer containment. A mixture score or
step count is the weighted sum of its three archived arm outcomes per question. Macro results
average the six dataset means, while micro results weight individual questions equally.
The observed step count is `0`, `1`, or `1 + count("Exit? No.")` for A, B or C, respectively.

For each paired comparison the vector is the question-wise difference between the frozen
policies, including in-sample realized steps. The bootstrap resamples groups within
dataset-composition strata. A cross-dataset group has one shared weight; strata use the same
vector of dataset counts for every group member list. Each draw preserves per-dataset
denominators, and no models are pooled as independent test queries. The reported interval
is the 2.5th–97.5th percentile of 10,000 paired draws. Two-sided p-values for feasible
comparisons use the centered bootstrap null and add one count to both numerator and
denominator. Holm adjustment uses the prespecified family of two XL EM tests.
For comparisons involving a test cap violation, the interval is descriptive and the
hypothesis test is suppressed. These are conditional intervals for the fixed training split.

For a query, EM regret is max arm EM minus selected EM; F1 regret replaces both values with
F1. The budgeted EM oracle sorts the least expensive correct arm for each solvable question.
Integer oracle capacity is floor(n × cap), and the fractional oracle for mixture
expectations can partially allocate the next cheapest correct answer. Budget regret is
the matching EM oracle minus policy EM, reported only for feasible policies.
Budget violation is max(0, realized mean steps − cap). Surplus budget is reported separately.

Classifier ECE uses ten equal-width confidence bins and the absolute discrepancy between
top-label confidence and observed accuracy, averaged with bin mass. Multiclass Brier is
the per-question sum of squared class probability errors; binary Brier is the squared
error of the arm’s predicted EM probability. NLL averages the negative natural log
probability assigned to the observed outcome. The calibration plots report bin counts and
observed frequencies. Model-selection temperature uses development validation only.

The Pareto frontier contains frozen test points undominated on quality and cost.
The matched-cost table interpolates between observed operating points at 1.0 realized
steps for F1 and EM. Its reverse comparison interpolates cost at the quality of fixed
single-step. These interpolations are descriptive and do not choose policies or produce
a matched-cost hypothesis test.

[Bootstrap contrasts](../results/tables/strategy_study/bootstrap.csv) ·
[Calibration](../results/tables/strategy_study/calibration.csv) ·
[Matched-cost diagnostics](../results/tables/strategy_study/matched_cost_descriptive.csv).

## Main inference

B+C minus the validation-optimal mixture was −0.67 EM percentage points with a 95% paired
interval of [−1.03, −0.30] and Holm-adjusted p=0.0022. B+C minus calibrated posterior
was +0.90 points [0.17, 1.63], Holm-adjusted p=0.0178. Both comparisons were budget-feasible.
The mixture was all B in the XL run, so the expected mixture and fixed-B contrasts coincide.
The MBA secondary EM difference was +1.33 points [0.40, 2.30], unadjusted p=0.0064.
The difference against unconstrained clean argmax is reported descriptively because it
does not meet the cap.
