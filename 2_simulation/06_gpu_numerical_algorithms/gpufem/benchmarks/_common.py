"""Shared helpers of the benchmark scripts: timing, CSV output, machine line."""
import csv
import os
import platform
import time
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"


def hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600}h{(s % 3600) // 60:02d}m{s % 60:02d}s"


def best_of(fn, repeats: int = 3):
    """Minimum wall time of `repeats` calls (the least disturbed one) and the last result."""
    best, out = float("inf"), None
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = fn()
        best = min(best, time.perf_counter() - t0)
    return best, out


def machine_line(threads: int) -> str:
    load = os.getloadavg()[0] if hasattr(os, "getloadavg") else float("nan")
    return (f"machine: {platform.machine()} {platform.processor()}, {os.cpu_count()} cores, "
            f"OpenMP threads {threads}, load average {load:.1f}, python {platform.python_version()}")


def write_csv(rows, name: str) -> Path:
    out = RESULTS / name
    out.parent.mkdir(exist_ok=True)
    fields = []
    for r in rows:
        fields += [k for k in r if k not in fields]
    with out.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    return out
