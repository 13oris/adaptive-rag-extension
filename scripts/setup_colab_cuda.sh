#!/usr/bin/env bash
set -euo pipefail
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
state="${COLAB_LOCAL:-/content/adaptive-rag-local}"
venv="$state/venv"
mkdir -p "$state"
python -m venv --system-site-packages "$venv"
"$venv/bin/python" -m pip install -r "$repo/requirements/colab-cuda.txt"
"$venv/bin/python" -m pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl
"$venv/bin/python" -m nltk.downloader -d "$state/nltk" punkt punkt_tab
"$venv/bin/python" -c 'import torch, transformers, peft, spacy, _jsonnet; print(torch.__version__, torch.version.cuda, transformers.__version__, peft.__version__)'
