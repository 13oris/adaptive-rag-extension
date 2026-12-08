# Limitations

- The outcome-derived class is a routing proxy. The first correct arm is labeled A, B or C,
  and all-wrong examples receive a single-hop/multi-hop fallback during target construction.
  The inference model sees only question text. Historical T5-Large decisions and checkpoints
  were unavailable. Its paper scores are reference values without paired inference.
- Fixed predictions compare complete retrieval-and-generation strategies. The arms differ in
  prompts, passages and reasoning sequences. Arm differences do not identify the causal effect of
  corpus access or of an additional retrieval call in isolation.
- The preregistered budget is mean retrieval-and-generate steps, defined by the released chain
  protocol. Retrieval calls, end-to-end latency and token usage are unobserved in the offline
  cache. No conversions between these resources were used. Each budget is a validation-selected
  operating point whose test cost can differ.
- The CPU replay preserves the validated cache and scorer. Multi-hop dev rows for MuSiQue
  and 2Wiki use released answer spans. Test rescoring established in baseline reproduction
  uses reconstructed MuSiQue aliases and raw 2Wiki aliases. This difference in reference
  coverage is a possible source of train/test shift.
- Apart from the seeded grouped split and fixed inference, the study has no additional
  training-seed or leave-one-dataset-out results. The bootstrap conditions on the frozen
  models, grouped partition and specific release. For design and error analysis, the
  six datasets are treated as equally weighted benchmark tasks.
- The compare-at-realized-cost interpolation is descriptive and contains an interpolation
  assumption between frozen operating points. Budget-infeasible results are presented
  with their actual steps. The fractional EM oracle is an upper bound for expected mixture
  results. F1 is scored for chosen arms with a separate per-question greedy F1 regret
  reference, without a budgeted F1 oracle.
- The near-duplicate audit used character overlap plus a single text review. Failure case
  examples use a fixed seed and case selection criteria, without independent blind annotation.
  Colab Drive mounting and Notebook 08 live generation remain pending.
