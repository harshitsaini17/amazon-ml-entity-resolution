"""Parquet IO, run logging, and per-step time and memory accounting."""
from __future__ import annotations

import json
import os
import platform
import resource
import sys
import shutil
import subprocess
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import polars as pl

ZSTD_LEVEL = 3
RUN_LOG = "reports/run_log.md"
RSS_SAMPLE_SECONDS = 0.1  # instrumentation cadence, not a model tunable
VALID_GATE_STATUS = frozenset({"PASS", "WARN", "FAIL"})
_LOG_HEADER = (
    "| timestamp | commit | step | wall | RSS at end | peak RSS (step) "
    "| peak RSS (process lifetime) |\n"
    "| --- | --- | --- | --- | --- | --- | --- |\n"
)
_ARROW_SCHEMA_KEY = b"ARROW:schema"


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
    earlier number. `step()` samples RSS directly for the per-step figure."""
    # ru_maxrss is KiB on Linux but bytes on macOS (which printed "5748 GB" there).
    per_gb = 2**30 if sys.platform == "darwin" else 2**20
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / per_gb, 2)


_GIT_COMMIT: str | None = None


def git_commit() -> str:
    """Resolved once per process: step() runs on every stage and a subprocess per call
    is pure overhead."""
    global _GIT_COMMIT
    if _GIT_COMMIT is None:
        try:
            _GIT_COMMIT = subprocess.run(
                ["git", "rev-parse", "--short", "HEAD"],
                capture_output=True, text=True, check=True, timeout=10,
            ).stdout.strip() or "unknown"
        except Exception:
            _GIT_COMMIT = "unknown"
    return _GIT_COMMIT


class _RssSampler:
    """Samples this process's RSS on a daemon thread so each step reports its own peak.

    The spec's runtime table asks for peak memory per step. A process high-water mark
    cannot answer that: every row after the heaviest step repeats the heaviest step's
    number, which is exactly the column a reader would use to find the problem step.
    """

    def __init__(self, interval: float = RSS_SAMPLE_SECONDS) -> None:
        import psutil

        self._proc = psutil.Process()
        self._interval = interval
        self._stop = threading.Event()
        self.peak_bytes = self._proc.memory_info().rss
        self._thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        while not self._stop.is_set():
            try:
                self.peak_bytes = max(self.peak_bytes, self._proc.memory_info().rss)
            except Exception:
                return  # the process is going away; the last sample stands
            self._stop.wait(self._interval)

    def __enter__(self) -> "_RssSampler":
        self._thread.start()
        return self

    def __exit__(self, *exc) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self.peak_bytes = max(self.peak_bytes, self._proc.memory_info().rss)
        except Exception:
            pass

    @property
    def peak_gb(self) -> float:
        return round(self.peak_bytes / 2**30, 2)


def _ensure_log_header(path: Path) -> None:
    """Guarantee the log opens with the current header.

    Matched exactly, not by prefix: the header has gained a column before, and an older
    header still begins with "| timestamp |". Appending today's rows under it would
    produce a table whose rows and columns disagree. A stale header means the format
    changed, so the old log is rotated aside rather than silently mixed or discarded.
    """
    expected_first = _LOG_HEADER.splitlines()[0]
    if not path.exists():
        path.write_text(_LOG_HEADER)
        return
    existing = path.read_text()
    first = existing.splitlines()[0] if existing.strip() else ""
    if first == expected_first:
        return
    if existing.strip():
        n = 1
        while (rotated := path.with_name(f"{path.stem}_legacy{n}{path.suffix}")).exists():
            n += 1
        rotated.write_text(existing)
        print(f"[step] run log format changed; previous log moved to {rotated}", flush=True)
    path.write_text(_LOG_HEADER)


@contextmanager
def step(name: str, log_path: str | Path = RUN_LOG):
    """Time a step; log wall time, RSS at end, this step's sampled peak, and the
    process-lifetime peak."""
    t0 = time.perf_counter()
    sampler = _RssSampler()
    try:
        with sampler:
            yield
    finally:
        elapsed = time.perf_counter() - t0
        path = Path(log_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        _ensure_log_header(path)
        with path.open("a") as fh:
            fh.write(
                f"| {time.strftime('%Y-%m-%d %H:%M:%S')} | {git_commit()} | {name} "
                f"| {elapsed:.1f}s | {current_rss_gb():.2f} GB "
                f"| {sampler.peak_gb:.2f} GB | {peak_rss_gb():.2f} GB |\n"
            )
        print(f"[step] {name}: {elapsed:.1f}s, rss={current_rss_gb():.2f}GB, "
              f"step_peak={sampler.peak_gb:.2f}GB, proc_peak={peak_rss_gb():.2f}GB, "
              f"avail={available_ram_gb():.2f}GB", flush=True)


def write_parquet(df: pl.DataFrame | pl.LazyFrame, path: str | Path,
                  partition_by=None, metadata: dict | None = None) -> None:
    """Write Parquet atomically.

    A partitioned write goes to a fresh temp directory that then replaces the target.
    Polars only overwrites the partitions it writes, so writing in place would leave
    partitions from an earlier run behind: a re-run after a config change, a shrink from
    full to dev mode, or a dropped country would silently read back rows generated under
    different settings, breaking the spec's determinism rule and inflating recall.
    """
    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    kwargs: dict = {"compression": "zstd", "compression_level": ZSTD_LEVEL, "statistics": True}
    if metadata:
        kwargs["metadata"] = {k: str(v) for k, v in metadata.items()}

    tmp = target.with_name(target.name + ".tmp")
    if partition_by:
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        frame.write_parquet(tmp, partition_by=partition_by, **kwargs)
        if target.exists():
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        os.replace(tmp, target)
    else:
        if tmp.exists():
            tmp.unlink()
        frame.write_parquet(tmp, **kwargs)
        os.replace(tmp, target)


def sink_parquet(lf: pl.LazyFrame, path: str | Path, metadata: dict | None = None) -> None:
    """Stream a LazyFrame to Parquet without collecting it.

    Stage 1 writes 12.5M rows on a machine with ~4 GB of RAM available and no free swap,
    so `write_parquet` (which collects first) cannot be used for the per-record frames.
    Atomic for the same reason as `write_parquet`: a crash mid-write must not leave a
    half-written file that the next stage would happily read.
    """
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_name(target.name + ".tmp")
    if tmp.exists():
        tmp.unlink()
    kwargs: dict = {"compression": "zstd", "compression_level": ZSTD_LEVEL, "statistics": True}
    if metadata:
        kwargs["metadata"] = {k: str(v) for k, v in metadata.items()}
    lf.sink_parquet(tmp, engine="streaming", **kwargs)
    os.replace(tmp, target)


def read_parquet_metadata(path: str | Path) -> dict:
    """Read back what `write_parquet(metadata=...)` stored.

    Polars puts that dict in the file's key-value metadata, not in the Arrow schema
    metadata, so reading `schema_arrow.metadata` returns nothing. G2.4 compares two
    config hashes read through here; if this returned {} the gate would compare None to
    None and pass no matter what, while claiming the check had been made.
    """
    import pyarrow.parquet as pq

    src = Path(path)
    if src.is_dir():
        parts = sorted(src.rglob("*.parquet"))
        if not parts:
            raise FileNotFoundError(f"no parquet files under {src}")
        src = parts[0]
    raw = pq.ParquetFile(src).metadata.metadata or {}
    return {
        k.decode(): v.decode()
        for k, v in raw.items()
        if k != _ARROW_SCHEMA_KEY
    }


def _json_default(obj):
    """Unwrap numpy scalars; refuse anything else.

    numpy floats subclass float and serialise as numbers, but numpy ints do not subclass
    int, so a `default=str` fallback quietly turns every int64 count from DuckDB or
    Polars into a quoted string. The report's arithmetic and any threshold comparison
    against a stored value would then be operating on text.
    """
    if hasattr(obj, "item"):
        return obj.item()
    raise TypeError(
        f"{type(obj).__name__} is not JSON-serialisable; convert it at the call site"
    )


def write_json(obj: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=_json_default))


def read_json(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def _cell(value) -> str:
    """Keep one gate row on one line of the table: an embedded pipe or newline would
    otherwise split a cell or inject what looks like an extra gate row."""
    return " ".join(str(value).replace("|", "\\|").split())


def write_gates(rows: list[dict], path: str | Path) -> bool:
    """rows: [{gate, threshold, measured, status}]. Returns True when no gate FAILed.

    A FAIL is never softened into a PASS, so both ways that could happen are errors: an
    unrecognised status string (a typo like "fail" would not match and would read as
    success) and an empty row list (a verify module that raised before appending anything
    would otherwise write a header-only table and report success).
    """
    if not rows:
        raise ValueError(
            f"write_gates got no rows for {path}; a stage with no evaluated gates must "
            "not be reported as passing"
        )
    bad = sorted({str(r.get("status")) for r in rows} - VALID_GATE_STATUS)
    if bad:
        raise ValueError(
            f"invalid gate status {bad} in {path}; expected one of {sorted(VALID_GATE_STATUS)}"
        )

    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = ["| Gate | Threshold | Measured | Status |", "| --- | --- | --- | --- |"]
    lines += [
        f"| {_cell(r['gate'])} | {_cell(r['threshold'])} | "
        f"{_cell(r['measured'])} | {r['status']} |"
        for r in rows
    ]
    Path(path).write_text("\n".join(lines) + "\n")
    for r in rows:
        print(f"  {r['status']:<5} {r['gate']}: {r['measured']} "
              f"(need {r['threshold']})", flush=True)
    return not any(r["status"] == "FAIL" for r in rows)
