#!/usr/bin/env bash
set -euo pipefail
state="${COLAB_LOCAL:-/content/adaptive-rag-local}/es"
version=8.19.9
home="$state/elasticsearch-$version"
mkdir -p "$state"
pid_file="$state/server.pid"
if [[ "${1:-}" = stop ]]; then
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
    if kill -0 "$pid" 2>/dev/null; then
      if ! ps -p "$pid" -o args= | grep -Eq 'elasticsearch|org.elasticsearch'; then
        echo 'PID does not belong to the local Elasticsearch service' >&2
        exit 1
      fi
      kill "$pid"
    fi
    rm -f "$pid_file"
  fi
  exit 0
fi
[[ "${1:-}" = start && "$(uname -s)" = Linux && "$(uname -m)" = x86_64 ]]
if curl -fsS --max-time 2 http://127.0.0.1:9200/ >"$state/health.json" 2>/dev/null; then
  python - "$state/health.json" "$version" <<'PY'
import json,sys
doc=json.load(open(sys.argv[1]))
assert doc["cluster_name"]=="adaptive-rag-colab" and doc["version"]["number"]==sys.argv[2], doc
PY
  exit 0
fi
if [[ ! -x "$home/bin/elasticsearch" ]]; then
  file="elasticsearch-$version-linux-x86_64.tar.gz"
  remote="https://artifacts.elastic.co/downloads/elasticsearch/$file"
  (
    cd "$state"
    curl -fLSs --retry 3 -o "$file.partial" "$remote"
    mv "$file.partial" "$file"
    curl -fLSs --retry 3 -o "$file.sha512" "$remote.sha512"
    sha512sum -c "$file.sha512"
    tar -xzf "$file"
    rm -f "$file" "$file.sha512"
  )
fi
mkdir -p "$state/data" "$state/logs" "$state/snapshots"
launcher=()
if [[ "$(id -u)" = 0 ]]; then
  if ! id adaptivees >/dev/null 2>&1; then useradd --system --no-create-home adaptivees; fi
  chown adaptivees "$state"
  chown -R adaptivees "$state/data" "$state/logs" "$state/snapshots" "$home/config"
  launcher=(runuser -u adaptivees --)
fi
"${launcher[@]}" env ES_JAVA_OPTS="-Xms${COLAB_ES_HEAP:-2g} -Xmx${COLAB_ES_HEAP:-2g}" \
  "$home/bin/elasticsearch" -d -p "$pid_file" \
  -Ecluster.name=adaptive-rag-colab -Enode.name=colab -Enetwork.host=127.0.0.1 -Ehttp.port=9200 \
  -Ediscovery.type=single-node -Expack.security.enabled=false -Expack.ml.enabled=false \
  -Eingest.geoip.downloader.enabled=false -Enode.store.allow_mmap=false \
  -Ecluster.routing.allocation.disk.watermark.low=12gb \
  -Ecluster.routing.allocation.disk.watermark.high=8gb \
  -Ecluster.routing.allocation.disk.watermark.flood_stage=5gb \
  "-Epath.data=$state/data" "-Epath.logs=$state/logs" "-Epath.repo=$state/snapshots"
for check in {1..90}; do
  if curl -fsS --max-time 2 http://127.0.0.1:9200/ >/dev/null 2>&1; then exit 0; fi
  sleep 1
done
tail -n 30 "$state/logs/adaptive-rag-colab.log" >&2
exit 1
