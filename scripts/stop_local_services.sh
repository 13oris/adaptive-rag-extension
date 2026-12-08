#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
state="${PHASE2_WORK:-$project/.cache-local-m3/phase2}/services"
part="${1:-all}"
case "$part" in es|retriever|llm|all) ;; *) echo "Usage: $0 [es|retriever|llm|all]" >&2; exit 2;; esac
for name in llm retriever es; do
  [[ "$part" = all || "$part" = "$name" ]] || continue
  file="$state/$name.pid"
  [[ -s "$file" ]] || continue
  pid="$(cat "$file")"
  if kill -0 "$pid" 2>/dev/null; then
    command_line="$(ps -p "$pid" -o command=)"
    case "$name:$command_line" in
      llm:*phase2_llm_server*|retriever:*phase2_retriever_server*|es:*adaptive-rag-phase2*) kill "$pid" ;;
      *) echo "Skipped $name: PID $pid belongs to another process." >&2; continue ;;
    esac
  fi
  rm "$file"
done
