# Routing error analysis

The original Adaptive-RAG question-level classifier decisions, logits and probabilities
were unavailable. The reported confusion matrices, entropy, confidence margin and transition
diagnostics apply to the new clean question-text classifier and the frozen replay policies.
The class label is the first EM-correct arm, with single-hop=B and multi-hop=C used when
all arms are wrong. The hindsight optimal arm is the cheapest EM-correct arm; the
heatmap has an explicit “None” category when no arm is correct.

- A is sufficient when A is correct. B is sufficient after A fails when A is wrong and
  B correct. C is essential when both A and B fail and C succeeds.
- A→B or B→C rescue means EM changes from 0 to 1, and harm means EM falls from 1 to 0.
  No C improvement over B means EM(C) ≤ EM(B). Retrieval harm versus A means at least
  one of B or C loses an A answer that was correct.
- Under-retrieval denotes a selected arm earlier than the first cheapest correct arm
  on a solvable question when the selected arm fails. Over-retrieval denotes a selected
  arm using more observed steps than the cheapest maximum-EM arm without EM benefit.
  The latter counts avoidable spend on all-wrong cases.
- Confidence/entropy figures report EM regret of the classifier’s argmax by fixed bins.
  Coverage curves are diagnostic only. Dataset and model rates are included.
- Forty-two seeded, nonduplicated examples span all-correct, all-wrong, rescue, harm and
  avoidable router failure. Each row includes the original A/B/C answers, gold, steps and
  both clean-classifier and proposed choices. This is a stratified case series, not a
  population estimate.

[Failure case CSV](../results/tables/strategy_study/failure_cases.csv) ·
[Failure rate CSV](../results/tables/strategy_study/failure_rates.csv) ·
[Transitions](../results/tables/strategy_study/transitions.csv) ·
[Clean classifier confusion](../results/figures/strategy_study/clean_classifier_confusion.pdf).

## FLAN-T5-XL findings

Among 3,000 questions, A was sufficient on 446, B was sufficient after A failed on 704,
and C was essential on 229. All strategies failed on 1,621. The A→B transition rescued
704 and harmed 105 cases. B→C rescued 256 and harmed 131. C did not improve EM over B
on 2,744 questions (91.47%). That includes both ties and regressions.

The clean classifier argmax under-retrieved on 141 and over-retrieved on 2,069 under the
definitions above. The frozen B+C policy counted 255 under-retrieval and 1,931
over-retrieval cases, and failed on 354 questions for which at least one arm was correct.
B+C selected no C at its primary operating point. Its 2Wiki test EM was 39.4% versus
41.6% for B, using 0.780 rather than 1.000 steps. TriviaQA was the only dataset with
a net EM gain versus B at this operating point (53.8% versus 53.6%).
The test transition and failure files retain every dataset and the two secondary LLMs.

## Paired arm changes and confidence

| XL transition | Rescued | Harmed | Net EM (pp), paired 95% CI | Additional steps/query |
| --- | ---: | ---: | ---: | ---: |
| A → B | 704 | 105 | +19.97 [18.27, 21.67] | 1.000 |
| A → C | 819 | 95 | +24.13 [22.37, 25.93] | 4.691 |
| B → C | 256 | 131 | +4.17 [2.93, 5.43] | 3.691 |

The counts pair all three cached answers for the same 3,000 XL questions. Among questions
B missed, C rescued 13.09%. Among questions B answered correctly, C harmed 12.54%.
The per-model and per-dataset table gives both denominators through the conditional rates
and the number of questions assessed. Each model's macro interval uses 10,000 stratified
group bootstrap draws. [Arm transitions](../results/tables/strategy_study/arm_rescue_harm.csv).

For XL, calibrated classifier entropy achieved AUROC 0.621 and AUPRC 0.134 for avoidable
error at an 8.60% positive rate. For any incorrect selected answer, entropy achieved
AUROC 0.428 and AUPRC 0.577 at a 62.63% positive rate. All-arm failures account for
1,621 of 1,879 incorrect argmax selections, so the two error targets differ substantially.
The tables also report uncertainty as one minus maximum posterior and as the negative
top-two margin. Outcome-derived label rows include the hop-based fallback in the
`000` stratum. The EM pattern and cheapest correct arm remain visible in each stratum.
[Confidence](../results/tables/strategy_study/confidence_discrimination.csv) ·
[Label patterns](../results/tables/strategy_study/complexity_patterns.csv).

Validation quintiles of XL's predicted B→C EM gain had observed test gains of
−0.48, +2.50, +1.86, +5.90 and +11.63 percentage points. The ends distinguish
questions with higher and lower observed gain, while adjacent bins can reverse.
The question-level C head's held-out MAE was 2.186 steps, compared with 2.270 for the
training-mean C predictor. The primary XL policy selected zero C routes, so this
prediction improvement did not contribute a measurable routing change at that cap.
[Gain bins](../results/tables/strategy_study/pairwise_gain_reliability.csv) ·
[C-step MAE](../results/tables/strategy_study/c_step_error.csv).

## Representative XL failures

- **MuSiQue, Commission of Truth and Friendship.** The frozen policy selected B and
  returned Susilo Bambang Yudhoyono. C returned the gold answer Francisco Guterres.
  The observed pattern was `001`, a missed opportunity for multi-step retrieval.
- **Natural Questions, voice of Ariel.** A returned the full gold name Jodi Marie
  Marzorati Benson. B and C returned Jodi Benson, and the frozen scorer assigned both
  EM 0. The answer strings show a name-variant scoring failure.
- **Natural Questions, hockey games in a season.** A and C answered 82. B returned a
  passage about a television broadcast and its audience. The router selected B, and
  the observed pattern was `101`.

These examples were drawn from the seeded failure sample. The interpretation is based
on the cached answers and gold strings. It has no independent second annotation.
[Sampled cases with arm outcomes](../results/tables/strategy_study/failure_cases.csv).
