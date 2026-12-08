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
