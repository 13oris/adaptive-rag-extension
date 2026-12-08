#!/usr/bin/env bash
set -euo pipefail
project="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project"
python="${LOCAL_M3_VENV:-$project/.venv-local-m3}/bin/python"
output="${1:-$project/results/phase3/reproduced}"
training_run="${2:-$project/results/phase3/training/run.json}"
export PYTORCH_ENABLE_MPS_FALLBACK=0
export NO_PROXY="127.0.0.1,localhost"

"$python" scripts/phase3_classifier_inference.py route --training-run "$training_run" --output "$output/classification"
# The classifier process and its MPS allocations have exited before starting XL.
trap 'scripts/stop_local_services.sh' EXIT
scripts/start_local_services.sh all
"$python" scripts/run_phase3_argmax.py --routes "$output/classification/routes.jsonl" --output "$output/end_to_end"
