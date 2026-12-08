#!/usr/bin/env python3
"""Check Apple GPU support and time identical synchronized CPU/MPS matmuls."""
import argparse
import statistics
import time

from _local_m3 import command, flush_json, memory, now, require_strict_mps_settings, runtime


def hardware():
    sysctl = {
        key: command("/usr/sbin/sysctl", "-n", key)
        for key in ("hw.model", "hw.physicalcpu", "hw.logicalcpu", "hw.perflevel0.physicalcpu",
                    "hw.perflevel1.physicalcpu", "hw.memsize")
    }
    disk = command("/usr/sbin/diskutil", "info", "/System/Volumes/Data")
    fields = ("Disk Size:", "Container Total Space:", "Container Free Space:",
              "Device Location:", "Solid State:")
    disk["stdout"] = "\n".join(
        line.strip() for line in disk["stdout"].splitlines() if line.strip().startswith(fields)
    )
    return {
        "sw_vers": command("/usr/bin/sw_vers"),
        "architecture": command("/usr/bin/uname", "-m"),
        "sysctl": sysctl,
        "gpu": command("/usr/sbin/system_profiler", "SPDisplaysDataType"),
        "ssd": disk,
        "df": command("/bin/df", "-h", "/System/Volumes/Data"),
        "git": command("git", "--version"),
        "homebrew": command("/opt/homebrew/bin/brew", "--version"),
    }


def multiply(torch, left, right, device, repeats):
    sync = torch.mps.synchronize if device == "mps" else lambda: None
    left, right = left.to(device), right.to(device)
    for _ in range(3):
        output = left @ right
    sync()
    times_ms = []
    for _ in range(repeats):
        sync()
        start = time.perf_counter()
        output = left @ right
        sync()
        times_ms.append((time.perf_counter() - start) * 1000)
    details = {
        "device": str(output.device),
        "milliseconds": times_ms,
        "median_ms": statistics.median(times_ms),
        "while_tensors_are_live": memory(torch),
    }
    return details, output.cpu()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--size", type=int, default=2048)
    parser.add_argument("--repeats", type=int, default=10)
    args = parser.parse_args()
    if min(args.size, args.repeats) < 1:
        parser.error("size and repeats must be positive")
    require_strict_mps_settings()
    import torch

    report = {
        "started_at": now(),
        "runtime": runtime(),
        "hardware": hardware(),
        "mps_built": torch.backends.mps.is_built(),
        "mps_available": torch.backends.mps.is_available(),
        "baseline_memory": memory(torch, host=True),
        "matrix_size": args.size,
        "dtype": "float32",
        "cpu_threads": torch.get_num_threads(),
        "cpu_fallback": "disabled",
        "status": "running",
    }
    flush_json(args.output, report)
    try:
        if not report["mps_available"]:
            raise RuntimeError("MPS is unavailable.")
        torch.manual_seed(9)
        left, right = (torch.rand(args.size, args.size) for _ in range(2))
        report["cpu"], cpu = multiply(torch, left, right, "cpu", args.repeats)
        report["mps"], gpu = multiply(torch, left, right, "mps", args.repeats)
        report["numerics"] = {
            "max_abs_difference": (cpu - gpu).abs().max().item(),
            "allclose": torch.allclose(cpu, gpu, rtol=1e-5, atol=1e-4),
            "cpu_at_0_0": cpu[0, 0].item(),
            "mps_at_0_0": gpu[0, 0].item(),
        }
        if not report["numerics"]["allclose"]:
            raise RuntimeError("CPU and MPS matmul outputs disagree.")
        report["status"] = "pass"
    except Exception as error:
        report.update(status="failed", error=f"{type(error).__name__}: {error}")
        raise
    finally:
        report.update(finished_at=now(), final_memory=memory(torch, host=True))
        flush_json(args.output, report)


if __name__ == "__main__":
    main()
