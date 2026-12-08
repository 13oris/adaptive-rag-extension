# Remaining blockers

| Scope | Status | Evidence and next action |
| --- | --- | --- |
| Historical adaptive replay | Blocked | Supply original `dict_id_pred_results.json` per generator or the authors’ fitted T5 checkpoints. Neither appeared in the pinned Git tree or release archives. |
| Original classifier probabilities | Blocked | Outcome-derived labels cannot substitute for classifier predictions. Historical logits and probabilities need the actual fitted weights. |
| Relative timing | Partial | Whole-run archive timings differ from 41 fixed-policy paper cells. Query timings and full benchmark conditions are unavailable. |
| Raw MuSiQue and HotpotQA | Partial | MuSiQue Drive quota and HotpotQA DNS failures prevent raw-source verification of aliases or spans. Their released files reproduce the published test answer metrics with the named scoring paths. |
| Managed Colab execution | Pending | Upload the ZIP and notebooks and authorize Drive. Notebook 03 requires the fitted checkpoint. CPU first. |
| Live generation/indexes | Deferred | Full generation needs the corpora/indexes, suitable compute and service access. Exact historical model snapshots could not be pinned from the release. |

Obtaining the historical route JSON files is sufficient to complete the adaptive answer and
step comparison. The upstream checkpoint request remains open. [Checkpoint issue](https://github.com/starsuzi/Adaptive-RAG/issues/16).
