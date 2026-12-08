# Experiment status

| Phase | Status | Outcome |
| --- | --- | --- |
| Research inspection | Verified | Paper v2 and immutable upstream commit documented, including source checksums and configs |
| Official artifacts and replay | Verified | Three release archives, raw 2Wiki aliases and 54,000 aligned strategy rows |
| Fixed baseline replay | Verified for answer metrics and steps | All nine macro F1 values match the paper; one higher-precision per-dataset F1 cell differs by 0.025 points |
| Historical timing | Partially verified | Archive timing ratios computed and compared |
| Historical adaptive baseline | Blocked | Original fitted classifiers or authentic routing decisions required |
| Classifier inference and resume | Partially verified | Synthetic CPU fixture and actual public tokenizer verified; historical inference pending |
| Colab notebooks | Partially verified | All four notebooks and the ZIP bootstrap passed local execution; managed Colab runtime and Drive auth pending |
| Automated tests | Verified | 13 unit tests, deterministic real replay, separate synthetic T5 CPU run and resume |
| New selector | Deferred | Experiment design preserved pending historical baseline verification |

## Follow-on strategy study

The CPU study of B+C, clean complexity routing, posterior and asymmetric loss controls,
MBA-style reward regression, mixtures and the budget oracle is complete for the three LLMs.
The 1.0-step XL setting was primary. B+C met its budget and improved over the posterior
comparator; it scored below the optimized mixture. All uncertainty intervals and observed
budget violations are retained. The historical Adaptive-RAG router remains a paper-only
reference. Notebook 08 is prepared as a separate reduced-corpus pilot.
[Experimental results](../reports/experimental_results.md).
