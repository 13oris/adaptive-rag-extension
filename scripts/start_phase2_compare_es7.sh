#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
phase2_work="${PHASE2_WORK:-$project/.cache-local-m3/phase2}"
if ! arch -x86_64 /usr/bin/true 2>/dev/null; then
  echo "Rosetta is required for the official Elasticsearch 7.10.2 macOS archive." >&2
  exit 1
fi
if lsof -nP -iTCP:19200 -sTCP:LISTEN -t >/dev/null 2>&1; then
  echo "Port 19200 is already in use." >&2
  exit 1
fi
mkdir -p "$phase2_work"/{downloads,es7-data,es7-logs}
asset=elasticsearch-7.10.2-darwin-x86_64.tar.gz
cd "$phase2_work/downloads"
base=https://artifacts.elastic.co/downloads/elasticsearch
if [[ ! -f "$asset" ]]; then
  curl -fsSL --retry 2 "$base/$asset" -o "$asset.partial"
  mv "$asset.partial" "$asset"
fi
if [[ ! -f "$asset.sha512" ]]; then
  curl -fsSL --retry 2 "$base/$asset.sha512" -o "$asset.sha512"
fi
shasum -a 512 -c "$asset.sha512"
if [[ ! -x "$phase2_work/elasticsearch-7.10.2/bin/elasticsearch" ]]; then
  tar -xzf "$asset" -C "$phase2_work"
fi
exec env ES_JAVA_OPTS="-Xms512m -Xmx512m -Dlog4j2.formatMsgNoLookups=true" \
  "$phase2_work/elasticsearch-7.10.2/bin/elasticsearch" \
  -Ecluster.name=adaptive-rag-phase2-compare7 -Enode.name=phase2-es7-compare \
  -Enetwork.host=127.0.0.1 -Ehttp.port=19200 -Ediscovery.type=single-node \
  -Expack.security.enabled=false -Expack.ml.enabled=false \
  -Ecluster.routing.allocation.disk.watermark.low=12gb \
  -Ecluster.routing.allocation.disk.watermark.high=8gb \
  -Ecluster.routing.allocation.disk.watermark.flood_stage=5gb \
  "-Epath.data=$phase2_work/es7-data" "-Epath.logs=$phase2_work/es7-logs"
