# Environment

Executed locally on Apple Silicon, Darwin arm64, macOS 27.2.1 (26B131), Git 2.39.5.
The initial workspace filesystem had 67 GiB free. Replay and fixed-policy scoring used CPU.
Replay Python was 3.14.3 with ftfy 6.3.1, ujson 5.11.0, NumPy 2.4.4 and Matplotlib 3.10.9.
The classifier fixture used Python 3.12.6 with PyTorch 2.8.0, Transformers 4.55.4 and
SentencePiece 0.2.1. Paper transcription was cross-checked with pypdf 7.3.0 and the paper
PDF. The pinned upstream tree stayed clean; its historical package stack was inspected but
not installed for live inference.

## Commands executed

From the extension repository root, with a sibling workspace `work/` containing the upstream
checkout and approved package downloads:

~~~
export PYTHONPATH=../../work/deps
export ADAPTIVE_RAG_UPSTREAM=../../work/Adaptive-RAG
export MPLCONFIGDIR=../../work/mpl
export XDG_CACHE_HOME=../../work/cache
python3 scripts/download_data.py --upstream ../../work/Adaptive-RAG
python3 scripts/inspect_data.py
python3 scripts/prepare_evaluation_gold.py --two-wiki ../../work/references/2wiki.zip
python3 scripts/build_cache.py --upstream ../../work/Adaptive-RAG
python3 scripts/reproduce_baselines.py
python3 -m unittest discover -s tests -v
shasum -a 256 data/processed/replay.jsonl.gz
~~~

The replay rebuild yielded SHA-256
`327e5c8cbab528029663f98f07db63dd42f33ba4c853ced534e6a29091f4df86` twice. The unit suite
passed all 13 tests with the pinned evaluator present. [Local reproduction log](../results/logs/local_reproduction.log).

The standalone CPU smoke uses the workspace-local Python 3.12 environment and the tokenizer
files in the source manifest. From the project root:

~~~
../../work/classifier-env/bin/python tests/smoke_classifier.py \
  --tokenizer ../../work/t5-tokenizer --output ../../work/classifier-smoke
../../work/classifier-env/bin/python scripts/classifier_inference.py \
  --checkpoint ../../work/classifier-smoke/model --llm flan_t5_xl \
  --data-root ../../work/classifier-smoke/data --output ../../work/classifier-smoke/recheck \
  --batch-size 2
~~~

Run the second command again with unchanged arguments to verify resume. The run exercises
synthetic questions and a seeded random T5 with the public T5-Large tokenizer.
[Classifier verification log](../results/logs/classifier_verified.log).

## Access and runtime limitations

The default restricted shell reported `Could not resolve host: github.com`; the approved
network command `git ls-remote https://github.com/starsuzi/Adaptive-RAG.git HEAD` resolved the
pinned commit and the authorized `git clone --no-checkout` retrieved it. The official
HotpotQA endpoint failed DNS and the MuSiQue Drive endpoint returned a quota page. No
OpenAI generation calls, paid API setup, Colab managed GPU or paid compute were used.

A Google AI Plus membership does not establish this account’s available Colab compute
units or GPU availability in South Korea. This work used neither an account balance nor an
assumption about one. [Google Colab FAQ](https://research.google.com/colaboratory/faq.html?hl=ko).

## Notebook checks

All four notebook documents passed nbformat validation and their code cells ran locally
twice with the ZIP payload. The local harness redirected Colab paths, disabled Drive, supplied
the pinned checkout and pre-installed the documented dependencies. Notebooks 01–02 replayed
official predictions. Notebook 03 scored synthetic inputs on its first pass and resumed
without re-scoring on its second pass. Managed Colab and Google Drive authorization
remain untested. [Notebook validation log](../results/logs/notebook_final_validation.log).
