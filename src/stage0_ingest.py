"""Stage 0: read every TSV exactly once into Parquet, explode labels, build the split.

Raw TSVs are never modified. Reader settings matter:
  - quote_char=None: addresses contain bare quote characters, and quote parsing
    would shift columns or swallow rows.
  - infer_schema=False: every column stays a string; IDs must not become integers.
  - no null_values list: a business may literally be called "NA" or "None", so only
    a truly empty field is missing.
  - encoding="utf8-lossy": malformed bytes become U+FFFD and are counted, not fatal.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl

from src.io_utils import write_parquet

SCHEMA_IN = ["entity_id", "business_name", "business_address", "country"]
GT_SCHEMA_IN = ["source1_entity_id", "matched_entity_ids"]
REPLACEMENT_CHAR = "�"

_READ_OPTS = dict(
    separator="\t",
    quote_char=None,
    has_header=True,
    infer_schema=False,
    encoding="utf8-lossy",
    truncate_ragged_lines=False,
)


def read_source_tsv(path: str | Path, source: int) -> pl.DataFrame:
    """One source TSV to the raw frame. Column order is fixed by SCHEMA_IN."""
    df = pl.read_csv(path, **_READ_OPTS)
    if df.columns != SCHEMA_IN:
        raise ValueError(f"unexpected header in {path}: {df.columns}")
    return df.select(
        pl.col("entity_id"),
        pl.lit(source, dtype=pl.Int8).alias("source"),
        pl.col("business_name").alias("name_raw"),
        pl.col("business_address").alias("address_raw"),
        pl.col("country").alias("country_raw"),
    )


def scan_file_integrity(path: str | Path, n_expected_fields: int) -> dict:
    """Streaming byte scan for G0.2: ragged rows and lossy-decode replacements.

    Independent of the Parquet reader on purpose: it is the cross-check that the
    reader did not silently drop or merge rows.
    """
    rows = malformed = replaced = 0
    with open(path, "rb") as fh:
        next(fh, None)  # header
        for line in fh:
            rows += 1
            text = line.rstrip(b"\r\n").decode("utf-8", errors="replace")
            if text.count("\t") + 1 != n_expected_fields:
                malformed += 1
            if REPLACEMENT_CHAR in text:
                replaced += text.count(REPLACEMENT_CHAR)
    return {"rows": rows, "malformed_rows": malformed, "replaced_chars": replaced}


def explode_ground_truth(path: str | Path) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """Ground truth to (gt_links, gt_entities, stats).

    Singletons keep a row in gt_entities with n_matches = 0 and contribute no link.
    `stats` carries the counts G0.5 needs: duplicate (s1_id, match_id) pairs are
    de-duplicated here, so the count is reported rather than silently dropped, and
    `s1_targets` counts match IDs that are themselves S1 records.
    """
    gt = pl.read_csv(path, **{**_READ_OPTS, "truncate_ragged_lines": True})
    if gt.columns != GT_SCHEMA_IN:
        raise ValueError(f"unexpected ground-truth header: {gt.columns}")
    gt = gt.rename({"source1_entity_id": "s1_id"})

    links = (
        gt.with_columns(pl.col("matched_entity_ids").fill_null("").str.split(","))
        # empty_as_null pinned: splitting "" yields [""], never an empty list, so this
        # cannot change our rows. Pinned anyway so the Polars 2.0 default flip is a
        # no-op here rather than a silent behaviour change in how singletons explode.
        .explode("matched_entity_ids", empty_as_null=True)
        .rename({"matched_entity_ids": "match_id"})
        .with_columns(pl.col("match_id").str.strip_chars())
        .filter(pl.col("match_id").is_not_null() & (pl.col("match_id") != ""))
        .with_columns(pl.col("match_id").str.slice(1, 1).cast(pl.Int8).alias("match_source"))
        .select("s1_id", "match_id", "match_source")
    )
    n_raw_links = links.height
    links = links.unique(subset=["s1_id", "match_id"], keep="first").sort("s1_id", "match_id")
    stats = {
        "raw_link_rows": n_raw_links,
        "duplicate_in_list": n_raw_links - links.height,
        "s1_targets": int((links["match_source"] == 1).sum()),
    }
    counts = links.group_by("s1_id").agg(
        pl.len().alias("n_matches"),
        (pl.col("match_source") == 2).sum().alias("n_s2"),
        (pl.col("match_source") == 3).sum().alias("n_s3"),
    )
    ents = (
        gt.select("s1_id")
        .join(counts, on="s1_id", how="left")
        .with_columns(
            pl.col("n_matches").fill_null(0).cast(pl.UInt32),
            pl.col("n_s2").fill_null(0).cast(pl.UInt32),
            pl.col("n_s3").fill_null(0).cast(pl.UInt32),
        )
        .with_columns((pl.col("n_matches") == 0).alias("is_singleton"))
        .sort("s1_id")
    )
    return links, ents, stats


def assign_split(ids: pl.DataFrame, modulus: int, threshold: int) -> pl.DataFrame:
    """val = md5(entity_id) % modulus < threshold. By S1 entity, never by pair."""
    buckets = [
        int(hashlib.md5(e.encode()).hexdigest(), 16) % modulus
        for e in ids["entity_id"].to_list()
    ]
    return ids.with_columns(
        pl.Series("split", ["val" if b < threshold else "fit" for b in buckets])
    ).sort("entity_id")


def run(cfg, split: str, mode: str) -> dict:
    ddir = Path(cfg.paths.dataset) / split
    adir = Path(cfg.paths.artifacts) / split
    expected = getattr(cfg.ingest.expected_rows, split)
    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash, "files": {}}

    for source in (1, 2, 3):
        tsv = ddir / f"{split}_source{source}.tsv"
        integrity = scan_file_integrity(tsv, len(SCHEMA_IN))
        df = read_source_tsv(tsv, source)
        if df.height != integrity["rows"]:
            raise AssertionError(
                f"{tsv}: reader produced {df.height} rows, byte scan saw {integrity['rows']}"
            )
        write_parquet(df.sort("entity_id"), adir / f"raw_s{source}.parquet")
        metrics["files"][f"source{source}"] = {
            **integrity,
            "rows_parquet": df.height,
            "rows_expected": getattr(expected, f"source{source}"),
        }
        del df

    if split == "train":
        gt_path = ddir / "train_ground_truth.tsv"
        links, ents, gt_stats = explode_ground_truth(gt_path)
        write_parquet(links, adir / "gt_links.parquet")
        write_parquet(ents, adir / "gt_entities.parquet")
        metrics["files"]["ground_truth"] = {
            **gt_stats,
            "rows": ents.height,
            "rows_expected": expected.ground_truth,
            "links": links.height,
            "singletons": int(ents["is_singleton"].sum()),
        }
        del links, ents
        s1_ids = pl.read_parquet(adir / "raw_s1.parquet", columns=["entity_id"])
        split_df = assign_split(s1_ids, cfg.split.val_modulus, cfg.split.val_threshold)
        write_parquet(split_df, adir / "split.parquet")
        counts = split_df["split"].value_counts()
        metrics["split_counts"] = {
            name: int(n) for name, n in zip(counts["split"].to_list(), counts["count"].to_list())
        }
    return metrics
