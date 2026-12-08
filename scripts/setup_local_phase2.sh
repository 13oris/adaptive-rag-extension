#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
phase2_work="${PHASE2_WORK:-$project/.cache-local-m3/phase2}"
phase2_venv="${LOCAL_M3_VENV:-$project/.venv-local-m3}"
export LOCAL_M3_VENV="$phase2_venv"
if [[ ! -x "$phase2_venv/bin/python" ]]; then
  scripts/setup_local_m3.sh
fi
python="$phase2_venv/bin/python"
"$python" -m pip install --only-binary=:all: -r requirements/local-m3-phase2.txt

download() {
  local algorithm="$1" hash="$2" url="$3" destination="$4"
  if [[ ! -f "$destination" ]]; then
    curl -fL --retry 2 "$url" -o "$destination.partial"
    printf '%s  %s\n' "$hash" "$destination.partial" | shasum -a "$algorithm" -c -
    mv "$destination.partial" "$destination"
  fi
  printf '%s  %s\n' "$hash" "$destination" | shasum -a "$algorithm" -c -
}

mkdir -p "$phase2_work"/{downloads,dataset,nltk/corpora,nltk/tokenizers}
if ! "$python" -c 'from importlib.metadata import version; assert version("en-core-web-sm") == "3.8.0"' 2>/dev/null; then
  spacy_asset=en_core_web_sm-3.8.0-py3-none-any.whl
  download 256 1932429db727d4bff3deed6b34cfc05df17794f4a52eeb26cf8928f7c1a0fb85 \
    "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/$spacy_asset" \
    "$phase2_work/downloads/$spacy_asset"
  "$python" -m pip install --no-deps "$phase2_work/downloads/$spacy_asset"
fi
"$python" -m pip check
es_asset="elasticsearch-8.19.9-darwin-aarch64.tar.gz"
download 512 f1f727f6af232ba8a5ad547330aaf535cec5f9cf2feaf370b98e2face197c3958ffadd80168ee64e7b2f4fa80c013bbc9733843aaa8682b42a400416b5cbc2b1 \
  "https://artifacts.elastic.co/downloads/elasticsearch/$es_asset" "$phase2_work/downloads/$es_asset"
if [[ ! -x "$phase2_work/elasticsearch-8.19.9/bin/elasticsearch" ]]; then
  tar -xzf "$phase2_work/downloads/$es_asset" -C "$phase2_work"
fi
download 256 98f839bf2fd5319f5c688aed77901a6d5c30b3b9f9f691ab9a8ecafb045ee0cd \
  'https://drive.usercontent.google.com/download?id=1tGdADlNjWFaHLeZZGShh2IRcpO6Lv24h&export=download&confirm=t' \
  "$phase2_work/dataset/musique_v1.0.zip"
nltk_base="https://raw.githubusercontent.com/nltk/nltk_data/550b6625bcef1f2abff2ff770a5a0d272c9c6b2a/packages"
download 256 48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b \
  "$nltk_base/corpora/stopwords.zip" "$phase2_work/nltk/corpora/stopwords.zip"
download 256 e57f64187974277726a3417ca6f181ec5403676c717672eef6a748a7b20e0106 \
  "$nltk_base/tokenizers/punkt_tab.zip" "$phase2_work/nltk/tokenizers/punkt_tab.zip"
if [[ ! -f "$phase2_work/nltk/tokenizers/punkt_tab/english/abbrev_types.txt" ]]; then
  unzip -qo "$phase2_work/nltk/tokenizers/punkt_tab.zip" -d "$phase2_work/nltk/tokenizers"
fi

if [[ ! -d "${ADAPTIVE_RAG_UPSTREAM:-$project/upstream/Adaptive-RAG}" ]]; then
  if [[ -n "${ADAPTIVE_RAG_UPSTREAM:-}" ]]; then
    echo "ADAPTIVE_RAG_UPSTREAM is not an existing checkout." >&2
    exit 1
  fi
  git clone https://github.com/starsuzi/Adaptive-RAG.git "$project/upstream/Adaptive-RAG"
  git -C "$project/upstream/Adaptive-RAG" checkout --detach 0c88670af8707667eb5c1163151bb5ce61b14acb
fi
"$python" scripts/benchmark_models.py --mode fetch flan-t5-xl
