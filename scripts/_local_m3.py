"""Shared Phase 1 model revisions, runtime telemetry and JSON output."""
import datetime
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import re
import resource
import subprocess

from _common import ROOT

os.environ.setdefault("HF_HOME", str(ROOT / ".cache-local-m3" / "huggingface"))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "90")

MODELS = {
    "t5-large": ("google-t5/t5-large", "150ebc2c4b72291e770f58e6057481c8d2ed331a"),
    "flan-t5-xl": ("google/flan-t5-xl", "7d6315df2c2fb742f0f5b556879d730926ca9001"),
    "flan-t5-large": ("google/flan-t5-large", "0613663d0d48ea86ba8cb3d7a44f0f65dc596a2a"),
}
MODEL_FILES = (
    "config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
    "special_tokens_map.json", "spiece.model", "*.safetensors", "*.safetensors.index.json",
)


def now():
    return datetime.datetime.now(datetime.UTC).isoformat(timespec="milliseconds")


def command(*argv):
    try:
        result = subprocess.run(argv, capture_output=True, text=True, timeout=15, check=False)
    except FileNotFoundError:
        return {"exit_code": 127, "stdout": "", "stderr": f"Command not found: {argv[0]}"}
    except subprocess.TimeoutExpired:
        return {"exit_code": 124, "stdout": "", "stderr": f"Command timed out: {argv[0]}"}
    return {
        "exit_code": result.returncode,
        "stdout": result.stdout.strip(),
        "stderr": result.stderr.strip(),
    }


def runtime():
    return {
        "architecture": platform.machine(),
        "macos": platform.mac_ver()[0],
        "python": platform.python_version(),
        "packages": {
            key: importlib.metadata.version(key)
            for key in ("torch", "transformers", "accelerate", "sentencepiece",
                        "protobuf", "safetensors", "huggingface-hub", "psutil")
        },
        "pytorch_environment": {
            key: os.environ.get(key)
            for key in ("PYTORCH_ENABLE_MPS_FALLBACK", "PYTORCH_MPS_HIGH_WATERMARK_RATIO",
                        "PYTORCH_MPS_LOW_WATERMARK_RATIO")
        },
    }


def require_strict_mps_settings():
    if os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK", "0") != "0":
        raise RuntimeError("Run with PYTORCH_ENABLE_MPS_FALLBACK=0.")
    if any(name in os.environ for name in (
        "PYTORCH_MPS_HIGH_WATERMARK_RATIO", "PYTORCH_MPS_LOW_WATERMARK_RATIO",
    )):
        raise RuntimeError("Run with PyTorch's default MPS memory watermarks.")


def memory(torch, *, host=False):
    import psutil

    sample = {
        "rss_bytes": psutil.Process().memory_info().rss,
        "peak_rss_bytes": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }
    if torch.backends.mps.is_available():
        sample.update(
            mps_live_bytes=torch.mps.current_allocated_memory(),
            mps_driver_bytes=torch.mps.driver_allocated_memory(),
            mps_recommended_max_bytes=torch.mps.recommended_max_memory(),
        )
    if host:
        pressure = command("/usr/bin/memory_pressure", "-Q")
        match = re.search(r"free percentage:\s*(\d+)%", pressure["stdout"])
        swap = command("/usr/sbin/sysctl", "-n", "vm.swapusage")
        sample["host"] = {
            "ram_total_bytes": psutil.virtual_memory().total,
            "ram_available_bytes": psutil.virtual_memory().available,
            "memory_pressure_free_percent": int(match[1]) if match else None,
            "memory_pressure_command": pressure,
            "swap_command": swap,
        }
        if swap["exit_code"] == 0:
            sample["host"]["swap_used_bytes"] = psutil.swap_memory().used
    return sample


def flush_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pending = path.with_suffix(path.suffix + ".tmp")
    pending.write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    pending.replace(path)
