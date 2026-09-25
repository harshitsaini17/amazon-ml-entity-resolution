"""Parquet IO, run logging, and per-step time and memory accounting."""
from __future__ import annotations

import json
import os
import platform
import resource
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path

import polars as pl

ZSTD_LEVEL = 3
RUN_LOG = "reports/run_log.md"
_LOG_HEADER = (
    "| timestamp | commit | step | wall | RSS at end | peak RSS (process lifetime) |\n"
    "| --- | --- | --- | --- | --- | --- |\n"
)


def machine_spec() -> dict:
    import psutil

    vm = psutil.virtual_memory()
    return {
        "cores": os.cpu_count(),
        "ram_total_gb": round(vm.total / 2**30, 1),
        "ram_available_gb": round(vm.available / 2**30, 1),
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def available_ram_gb() -> float:
    import psutil

    return round(psutil.virtual_memory().available / 2**30, 2)


def current_rss_gb() -> float:
    import psutil

    return round(psutil.Process().memory_info().rss / 2**30, 2)


def peak_rss_gb() -> float:
    """Process high-water mark since start, NOT a per-step peak: ru_maxrss only ever
    rises, so a step that used less memory than an earlier one still reports the
    earlier number. Logged as such."""
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)


def git_commit() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True, text=True, check=True, timeout=10,
        ).stdout.strip()
    except Exception:
        return "unknown"


@contextmanager
def step(name: str, log_path: str | Path = RUN_LOG):
    """Time a step; log wall time, RSS at end, and the process-lifetime peak."""
    t0 = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - t0
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(_LOG_HEADER)
        with path.open("a") as fh:
            fh.write(
                f"| {time.strftime('%Y-%m-%d %H:%M:%S')} | {git_commit()} | {name} "
                f"| {elapsed:.1f}s | {current_rss_gb():.2f} GB | {peak_rss_gb():.2f} GB |\n"
            )
        print(f"[step] {name}: {elapsed:.1f}s, rss={current_rss_gb():.2f}GB, "
              f"peak={peak_rss_gb():.2f}GB, avail={available_ram_gb():.2f}GB", flush=True)


def write_parquet(df: pl.DataFrame | pl.LazyFrame, path: str | Path,
                  partition_by=None, metadata: dict | None = None) -> None:
    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict = {"compression": "zstd", "compression_level": ZSTD_LEVEL, "statistics": True}
    if metadata:
        kwargs["metadata"] = {k: str(v) for k, v in metadata.items()}
    if partition_by:
        target.mkdir(parents=True, exist_ok=True)
        frame.write_parquet(target, partition_by=partition_by, **kwargs)
    else:
        frame.write_parquet(target, **kwargs)


def read_parquet_metadata(path: str | Path) -> dict:
    import pyarrow.parquet as pq

    src = Path(path)
    if src.is_dir():
        src = next(iter(sorted(src.rglob("*.parquet"))))
    raw = pq.ParquetFile(src).schema_arrow.metadata or {}
    return {k.decode(): v.decode() for k, v in raw.items()}


def write_json(obj: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def write_gates(rows: list[dict], path: str | Path) -> bool:
    """rows: [{gate, threshold, measured, status}]. Returns True when no gate FAILed.
    A FAIL is never softened into a PASS."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = ["| Gate | Threshold | Measured | Status |", "| --- | --- | --- | --- |"]
    lines += [
        f"| {r['gate']} | {r['threshold']} | {r['measured']} | {r['status']} |" for r in rows
    ]
    Path(path).write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"  {r['status']:<5} {r['gate']}: {r['measured']} (need {r['threshold']})", flush=True)
    return not any(r["status"] == "FAIL" for r in rows)
