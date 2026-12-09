#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
python="${LOCAL_M3_VENV:-$project/.venv-local-m3}/bin/python"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export NO_PROXY="127.0.0.1,localhost"
export PYTHONUNBUFFERED=1
"$python" scripts/run_phase4.py classify
trap 'scripts/stop_local_services.sh' EXIT
scripts/start_local_services.sh all
"$python" scripts/run_phase4.py live --count 10
"$python" scripts/run_phase4.py pilot
"$python" scripts/run_phase4.py live --count 30
"$python" scripts/summarize_phase4.py
