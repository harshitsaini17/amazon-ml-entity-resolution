"""IO contracts that gates depend on. Each test here pins a failure that would make a
gate pass while claiming to have checked something."""
import json

import polars as pl
import pytest

from src.io_utils import (
    read_parquet_metadata,
    write_gates,
    write_json,
    write_parquet,
)


def test_config_hash_survives_a_round_trip(tmp_path):
    """G2.4 compares the config hash stored in two candidate files. Polars writes
    metadata into the file's key-value metadata, not the Arrow schema metadata; reading
    the wrong one returns {} and the gate compares None to None and always passes."""
    path = tmp_path / "x.parquet"
    write_parquet(pl.DataFrame({"a": [1]}), path, metadata={"config_hash": "9c0b2fd2e9f4"})
    assert read_parquet_metadata(path)["config_hash"] == "9c0b2fd2e9f4"


def test_config_hash_survives_a_partitioned_round_trip(tmp_path):
    """candidates.parquet is the partitioned output, so this is the case G2.4 uses."""
    path = tmp_path / "parts.parquet"
    write_parquet(pl.DataFrame({"country": ["US", "IN"], "v": [1, 2]}), path,
                  partition_by="country", metadata={"config_hash": "abc123"})
    assert read_parquet_metadata(path)["config_hash"] == "abc123"


def test_differing_hashes_do_not_compare_equal(tmp_path):
    a, b = tmp_path / "a.parquet", tmp_path / "b.parquet"
    write_parquet(pl.DataFrame({"v": [1]}), a, metadata={"config_hash": "aaa"})
    write_parquet(pl.DataFrame({"v": [1]}), b, metadata={"config_hash": "bbb"})
    assert read_parquet_metadata(a)["config_hash"] != read_parquet_metadata(b)["config_hash"]


def test_partitioned_rewrite_leaves_no_stale_partition(tmp_path):
    """Polars only overwrites the partitions it writes. A shrinking re-run (dev mode, a
    smaller sample, a dropped country) would otherwise read back rows generated under a
    different config, breaking determinism and inflating recall."""
    path = tmp_path / "parts.parquet"
    write_parquet(pl.DataFrame({"country": ["US", "IN", "FR"], "v": [1, 2, 3]}),
                  path, partition_by="country")
    write_parquet(pl.DataFrame({"country": ["US", "IN"], "v": [1, 2]}),
                  path, partition_by="country")
    assert sorted(p.name for p in path.iterdir()) == ["country=IN", "country=US"]
    assert pl.read_parquet(str(path / "**" / "*.parquet")).height == 2


def test_missing_parquet_directory_names_the_path(tmp_path):
    empty = tmp_path / "empty.parquet"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="empty.parquet"):
        read_parquet_metadata(empty)


def test_integer_counts_stay_numbers_in_json(tmp_path):
    """numpy floats subclass float and serialise as numbers, but numpy ints do not
    subclass int, so a default=str fallback quietly quotes every int64 count coming out
    of DuckDB or Polars."""
    np = pytest.importorskip("numpy")
    path = tmp_path / "m.json"
    write_json({"n": np.int64(5), "f": np.float64(0.97)}, path)
    loaded = json.loads(path.read_text())
    assert loaded["n"] == 5 and isinstance(loaded["n"], int)
    assert loaded["f"] == pytest.approx(0.97)


def test_unknown_json_type_raises_rather_than_being_stringified(tmp_path):
    with pytest.raises(TypeError, match="not JSON-serialisable"):
        write_json({"bad": object()}, tmp_path / "m.json")


def test_write_gates_returns_false_on_a_failure(tmp_path):
    rows = [{"gate": "G0.1", "threshold": "0", "measured": "1", "status": "FAIL"}]
    assert write_gates(rows, tmp_path / "g.md") is False


def test_write_gates_passes_when_all_pass_or_warn(tmp_path):
    rows = [
        {"gate": "G0.1", "threshold": "0", "measured": "0", "status": "PASS"},
        {"gate": "G0.2", "threshold": "0", "measured": "0", "status": "WARN"},
    ]
    assert write_gates(rows, tmp_path / "g.md") is True


def test_write_gates_rejects_an_unrecognised_status(tmp_path):
    """"fail" does not equal "FAIL", so a typo would read as success."""
    rows = [{"gate": "G0.1", "threshold": "0", "measured": "1", "status": "fail"}]
    with pytest.raises(ValueError, match="invalid gate status"):
        write_gates(rows, tmp_path / "g.md")


def test_write_gates_rejects_an_empty_row_list(tmp_path):
    """A verify module that raised before appending any row would otherwise write a
    header-only table and report success."""
    with pytest.raises(ValueError, match="no rows"):
        write_gates([], tmp_path / "g.md")


def test_gate_cells_cannot_inject_extra_table_rows(tmp_path):
    path = tmp_path / "g.md"
    write_gates([{"gate": "G0.1", "threshold": "0",
                  "measured": "a\n| FAKE | 0 | 0 | PASS |", "status": "PASS"}], path)
    assert len(path.read_text().strip().splitlines()) == 3   # header, rule, one row
    assert "FAKE" in path.read_text()                        # escaped, not dropped


def test_step_rotates_a_log_whose_header_has_a_different_shape(tmp_path):
    """The header has gained a column before, and the older one also starts with
    "| timestamp |". A prefix check would append today's 7-column rows under a
    6-column header and produce a table whose rows and columns disagree."""
    from src.io_utils import _LOG_HEADER, step

    log = tmp_path / "run_log.md"
    log.write_text(
        "| timestamp | commit | step | wall | RSS at end | peak RSS (process lifetime) |\n"
        "| --- | --- | --- | --- | --- | --- |\n"
        "| 2026-09-25 23:28:17 | abc1234 | old step | 1.0s | 0.5 GB | 2.0 GB |\n"
    )
    with step("new step", log_path=log):
        pass

    text = log.read_text()
    assert text.startswith(_LOG_HEADER)
    assert "old step" not in text                        # not mixed in
    assert (tmp_path / "run_log_legacy1.md").exists()    # and not lost either
    widths = {line.count("|") for line in text.strip().splitlines()}
    assert len(widths) == 1                              # every row matches the header


def test_step_appends_under_a_matching_header(tmp_path):
    from src.io_utils import step

    log = tmp_path / "run_log.md"
    for name in ("first", "second"):
        with step(name, log_path=log):
            pass
    lines = log.read_text().strip().splitlines()
    assert len(lines) == 4                               # header, rule, two rows
    assert not list(tmp_path.glob("*legacy*"))


def test_peak_rss_uses_bytes_on_macos(monkeypatch):
    """macOS reports ru_maxrss in bytes, Linux in KiB; both must print ~GB."""
    import resource
    import types
    from src import io_utils
    fake = types.SimpleNamespace(ru_maxrss=3 * 2**30)          # 3 GiB in bytes
    monkeypatch.setattr(resource, "getrusage", lambda who: fake)
    monkeypatch.setattr(io_utils.sys, "platform", "darwin")
    assert io_utils.peak_rss_gb() == 3.0
    fake.ru_maxrss = 3 * 2**20                                  # 3 GiB in KiB
    monkeypatch.setattr(io_utils.sys, "platform", "linux")
    assert io_utils.peak_rss_gb() == 3.0
