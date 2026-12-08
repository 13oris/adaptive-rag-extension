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
