#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"
local_python="${LOCAL_M3_VENV:-$project_dir/.venv-local-m3}/bin/python"
local_output="${LOCAL_M3_OUTPUT:-$project_dir/results/local_m3/reproduced}"
export PYTORCH_ENABLE_MPS_FALLBACK=0
mkdir -p "$local_output"
"$local_python" scripts/check_mps.py --output "$local_output/mps.json"
"$local_python" scripts/benchmark_models.py --mode fetch t5-large flan-t5-xl

probe_status=0
run_probe() {
  "$local_python" scripts/benchmark_models.py "$@" || probe_status=1
}
run_probe t5-large --output "$local_output/t5-large-fp16.json"
run_probe flan-t5-xl --output "$local_output/flan-t5-xl-fp16.json"
run_probe --mode compare --device cpu --dtype fp32 t5-large \
  --output "$local_output/t5-large-cpu-fp32.json"
run_probe --mode sequential t5-large flan-t5-xl \
  --output "$local_output/sequential.json"
run_probe --mode coresident t5-large flan-t5-xl \
  --output "$local_output/coresident.json"
run_probe --mode stress flan-t5-xl --output "$local_output/stress.json"
run_probe --mode compare --device cpu --dtype fp32 flan-t5-xl \
  --output "$local_output/flan-t5-xl-cpu-fp32.json"
run_probe --dtype bf16 flan-t5-xl --output "$local_output/flan-t5-xl-bf16.json"
run_probe --mode sequential --generator-dtype bf16 t5-large flan-t5-xl \
  --output "$local_output/sequential-xl-bf16.json"
run_probe --mode coresident --generator-dtype bf16 t5-large flan-t5-xl \
  --output "$local_output/coresident-xl-bf16.json"
run_probe --mode stress --dtype bf16 flan-t5-xl --output "$local_output/stress-xl-bf16.json"
exit "$probe_status"
