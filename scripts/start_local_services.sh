#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
phase2_work="${PHASE2_WORK:-$project/.cache-local-m3/phase2}"
phase2_venv="${LOCAL_M3_VENV:-$project/.venv-local-m3}"
phase2_es="${PHASE2_ES_HOME:-$phase2_work/elasticsearch-8.19.9}"
part="${1:-all}"
mkdir -p "$phase2_work/services"
export PHASE2_WORK="$phase2_work"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export NO_PROXY="127.0.0.1,localhost"
export PYTHONUNBUFFERED=1

start() {
  local name="$1" port="$2" timeout="$3"
  shift 3
  local url="http://127.0.0.1:$port/"
  local pid_file="$phase2_work/services/$name.pid"
  local log="$phase2_work/services/$name.log"
  if [[ -s "$pid_file" ]] && kill -0 "$(cat "$pid_file")" 2>/dev/null; then
    curl -fsS --max-time 3 "$url" > /dev/null
    return
  fi
  if lsof -nP -iTCP:"$port" -sTCP:LISTEN -t >/dev/null 2>&1; then
    echo "Port $port is already in use." >&2
    return 1
  fi
  nohup "$@" </dev/null >>"$log" 2>&1 &
  local child=$!
  printf '%s\n' "$child" > "$pid_file"
  local attempt
  for ((attempt=0; attempt<timeout; attempt++)); do
    if curl -fsS --max-time 2 "$url" >/dev/null 2>&1; then
      printf '%s ready on %s\n' "$name" "$url"
      return
    fi
    if ! kill -0 "$child" 2>/dev/null; then
      break
    fi
    sleep 1
  done
  tail -n 40 "$log" >&2
  return 1
}

case "$part" in es|retriever|llm|all) ;; *) echo "Usage: $0 [es|retriever|llm|all]" >&2; exit 2;; esac
if [[ "$part" = es || "$part" = all ]]; then
  mkdir -p "$phase2_work/es-data" "$phase2_work/es-logs"
  start es 9200 120 env ES_JAVA_OPTS="-Xms512m -Xmx512m" "$phase2_es/bin/elasticsearch" \
    -Ecluster.name=adaptive-rag-phase2 -Enode.name=phase2-m3 \
    -Enetwork.host=127.0.0.1 -Ehttp.port=9200 -Ediscovery.type=single-node \
    -Ecluster.routing.allocation.disk.watermark.low=12gb \
    -Ecluster.routing.allocation.disk.watermark.high=8gb \
    -Ecluster.routing.allocation.disk.watermark.flood_stage=5gb \
    -Expack.security.enabled=false -Expack.ml.enabled=false -Eingest.geoip.downloader.enabled=false \
    "-Epath.data=$phase2_work/es-data" "-Epath.logs=$phase2_work/es-logs"
fi
if [[ "$part" = retriever || "$part" = all ]]; then
  start retriever 8000 60 "$phase2_venv/bin/python" -m uvicorn \
    --app-dir scripts phase2_retriever_server:app --host 127.0.0.1 --port 8000 --no-access-log
fi
if [[ "$part" = llm || "$part" = all ]]; then
  start llm 8010 180 "$phase2_venv/bin/python" -m uvicorn \
    --app-dir scripts phase2_llm_server:app --host 127.0.0.1 --port 8010 --no-access-log \
    --http h11 --h11-max-incomplete-event-size 131072
fi
