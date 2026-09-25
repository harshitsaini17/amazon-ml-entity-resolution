"""Stage 1's end-to-end contract, on a small synthetic split.

The spec requires sorted output and that re-running a stage produce identical output. Both
were broken and neither was caught by a unit test: `add_name_freq` joins, the streaming
engine does not preserve input order across a join, and nothing sorted the result. Two full
runs produced the same 12.5M rows in different orders and different files, while every
metric matched — so only a byte comparison of two real runs can pin this.

Small enough to run twice in a test, and it exercises the real `run()`: the frozen column
list, the sort, the metadata stamp and the intermediate cleanup.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest
import yaml

from src.config import load_config
from src.io_utils import read_parquet_metadata
from src.stage1_normalize import NORM_COLUMNS, run

RAW_SCHEMA = ["entity_id", "source", "name_raw", "address_raw", "country_raw"]

# Deliberately unsorted, and with an id whose string order differs from its numeric order,
# so a sort that silently relies on input order cannot pass.
S1_ROWS = [
    ("S1-9", 1, "Shree Ram Traders Pvt Ltd", "12 MG Road, Bengaluru 560001", "India"),
    ("S1-10", 1, "Acme Corporation", "44 Main Street, Springfield 12345", "US"),
    ("S1-2", 1, "Café Lenvol SASU", "6 Rue d'Avelooze, Nantes", "France"),
]
S2_ROWS = [
    ("S2-7", 2, "Shree Ram Traders", "MG Road, Bengaluru", "india"),
    ("S2-3", 2, "ACME Corp.", "44 Main St, Springfield", "us"),
]
S3_ROWS = [
    ("S3-5", 3, "शर्मा ट्रेडर्स", "Near Big Bazaar, Pune", "India"),
    ("S3-1", 3, "Lenvol", "Nantes", "france"),
]
# Every train S1 must appear in the ground truth (G0.4); S1-2 is a singleton.
GT_LINKS = [("S1-9", "S2-7", 2), ("S1-10", "S2-3", 2), ("S1-9", "S3-5", 3)]


def _write_split(adir, with_labels: bool) -> None:
    adir.mkdir(parents=True, exist_ok=True)
    for source, rows in ((1, S1_ROWS), (2, S2_ROWS), (3, S3_ROWS)):
        pl.DataFrame(rows, schema=RAW_SCHEMA, orient="row").with_columns(
            pl.col("source").cast(pl.Int8)
        ).write_parquet(adir / f"raw_s{source}.parquet")
    if with_labels:
        pl.DataFrame(
            GT_LINKS, schema=["s1_id", "match_id", "match_source"], orient="row"
        ).with_columns(pl.col("match_source").cast(pl.Int8)).write_parquet(
            adir / "gt_links.parquet"
        )


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """The real config with `paths.artifacts` redirected, so the tuned values under test
    are the shipped ones rather than a stub that could drift from them."""
    tree = yaml.safe_load(Path("configs/default.yaml").read_text())
    tree["paths"]["artifacts"] = str(tmp_path / "artifacts")
    # A floor of 1: this split has a handful of names, and the shipped thresholds would
    # promote no affix at all, leaving nothing for the stripping path to exercise.
    tree["stage1"]["suffix"]["min_count"] = 1
    tree["stage1"]["suffix"]["droppability_min_pairs"] = 1
    tree["stage1"]["suffix"]["unlabeled_min_distinct_heads"] = 1
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(tree))
    monkeypatch.chdir(tmp_path)
    cfg = load_config(path)
    _write_split(tmp_path / "artifacts" / "train", with_labels=True)
    _write_split(tmp_path / "artifacts" / "test", with_labels=False)
    return cfg


def _norm(cfg, split: str) -> pl.DataFrame:
    return pl.read_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")


@pytest.mark.parametrize("split", ["train", "test"])
def test_output_is_sorted_and_has_exactly_the_frozen_columns(cfg, split):
    metrics = run(cfg, split, "full")
    out = _norm(cfg, split)
    assert out.columns == NORM_COLUMNS
    assert out["entity_id"].is_sorted()
    assert out.height == len(S1_ROWS) + len(S2_ROWS) + len(S3_ROWS)
    assert metrics["rows"] == metrics["rows_in"] == out.height


@pytest.mark.parametrize("split", ["train", "test"])
def test_rerunning_the_stage_produces_byte_identical_output(cfg, split):
    """The spec's determinism rule. Metrics matching is not enough: two real runs matched on
    every metric and still wrote different files, because the rows came out in a different
    order."""
    target = Path(cfg.paths.artifacts) / split / "norm.parquet"
    run(cfg, split, "full")
    first = target.read_bytes()
    run(cfg, split, "full")
    assert target.read_bytes() == first


def test_metadata_records_the_config_hash_and_mode(cfg):
    run(cfg, "train", "full")
    meta = read_parquet_metadata(Path(cfg.paths.artifacts) / "train" / "norm.parquet")
    assert meta["config_hash"] == cfg.hash
    assert meta["mode"] == "full" and meta["split"] == "train" and meta["stage"] == "1"


def test_intermediates_are_removed(cfg):
    """`norm_pre` and `pairs_tmp` are scratch. Left behind they would be read back by a
    later run as though they were outputs, and they are large on the real split."""
    run(cfg, "train", "full")
    left = {p.name for p in (Path(cfg.paths.artifacts) / "train").iterdir()}
    assert "norm_pre.parquet" not in left and "pairs_tmp.parquet" not in left


def test_a_split_without_labels_uses_train_labels(cfg):
    """Test has no ground truth. Its affixes must still be judged by train's pairs for the
    countries that have them, or every country falls to the shape rule and real name words
    get stripped."""
    metrics = run(cfg, "test", "full")
    assert metrics["affixes"]["label_source"] == "train"
    assert metrics["labeled_countries"] >= 1


def test_non_latin_name_survives_normalization(cfg):
    """S3-5's name is Devanagari. Removing combining marks from it would mangle the word and
    split it into tokens that were never there."""
    run(cfg, "train", "full")
    row = _norm(cfg, "train").filter(pl.col("entity_id") == "S3-5").row(0, named=True)
    assert row["name_norm"] == "शर्मा ट्रेडर्स"
    assert row["addr_landmark"] is True
