#!/usr/bin/env bash
set -euo pipefail
project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
local_python="${PYTHON_BIN:-python3.12}"
local_venv="${LOCAL_M3_VENV:-$project_dir/.venv-local-m3}"
"$local_python" -c '
import platform, sys
if (sys.platform, platform.machine(), sys.version_info[:2]) != ("darwin", "arm64", (3, 12)):
    raise SystemExit("Use native arm64 Python 3.12 on macOS.")
'
"$local_python" -m venv "$local_venv"
"$local_venv/bin/python" -m pip install --only-binary=:all: -r "$project_dir/requirements/local-m3.txt"
"$local_venv/bin/python" -m pip check
