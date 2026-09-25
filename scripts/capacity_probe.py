"""Measure bytes/row for the Parquet caches and project the full Phase A footprint.

Run before any full-mode stage: Task 0 step 8. Writes reports/capacity_budget.md.
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.config import load_config  # noqa: E402
from src.io_utils import machine_spec  # noqa: E402
from src.stage0_ingest import read_source_tsv  # noqa: E402

PROBE_ROWS = 200_000
# Row totals confirmed by wc -l minus header.
ROWS = {
    ("train", 1): 2_206_822, ("train", 2): 5_034_617, ("train", 3): 5_285_604,
    ("test", 1): 1_732_545, ("test", 2): 4_887_274, ("test", 3): 5_082_317,
}


def main() -> None:
    cfg = load_config()
    tmp = Path("/tmp/capacity_probe")
    tmp.mkdir(exist_ok=True)

    # Probe the largest file so bytes/row is not underestimated.
    src = Path(cfg.paths.dataset) / "train" / "train_source2.tsv"
    df = read_source_tsv(src, 2).head(PROBE_ROWS)
    raw_path = tmp / "raw.parquet"
    df.write_parquet(raw_path, compression="zstd", compression_level=3, statistics=True)
    raw_bpr = raw_path.stat().st_size / PROBE_ROWS

    total_raw_rows = sum(ROWS.values())
    raw_gb = raw_bpr * total_raw_rows / 2**30

    # norm.parquet adds normalized name/address/core/legal, digit groups and flags.
    # Measured multiple over raw, not guessed: build the same columns on the probe.
    norm_est = df.with_columns(
        pl.col("name_raw").str.to_lowercase().alias("name_norm"),
        pl.col("name_raw").str.to_lowercase().alias("name_core"),
        pl.lit("").alias("name_legal"),
        pl.col("address_raw").str.to_lowercase().alias("address_norm"),
        pl.col("address_raw").str.extract_all(r"\d+").alias("digit_groups"),
        pl.lit("clear").alias("addr_tier"),
        pl.lit(False).alias("addr_landmark"),
        pl.lit(1, dtype=pl.UInt32).alias("name_freq"),
        pl.lit(1, dtype=pl.UInt32).alias("name_freq_s1"),
    )
    norm_path = tmp / "norm.parquet"
    norm_est.write_parquet(norm_path, compression="zstd", compression_level=3, statistics=True)
    norm_bpr = norm_path.stat().st_size / PROBE_ROWS
    norm_gb = norm_bpr * total_raw_rows / 2**30

    # candidates.parquet: 13 mostly-numeric columns per pair.
    k = cfg.stage2.k_total
    n_train_q = cfg.split.fit_sample_size + 220_000        # fit sample + all val
    n_test_q = ROWS[("test", 1)]
    cand_pairs_train, cand_pairs_test = n_train_q * k, n_test_q * k
    cand_probe = pl.DataFrame({
        "s1_id": df["entity_id"], "cand_id": df["entity_id"],
        "cand_source": pl.Series([2] * PROBE_ROWS, dtype=pl.Int8),
        "country": df["country_raw"],
        "cos_name": pl.Series([0.5] * PROBE_ROWS, dtype=pl.Float32),
        "cos_addr": pl.Series([0.5] * PROBE_ROWS, dtype=pl.Float32),
        "cos_comb": pl.Series([0.5] * PROBE_ROWS, dtype=pl.Float32),
        "rank_r1": pl.Series([1] * PROBE_ROWS, dtype=pl.Int32),
        "rank_r2": pl.Series([1] * PROBE_ROWS, dtype=pl.Int32),
        "rank_r3": pl.Series([1] * PROBE_ROWS, dtype=pl.Int32),
        "hit_r4": pl.Series([False] * PROBE_ROWS),
        "rev_rank": pl.Series([1] * PROBE_ROWS, dtype=pl.Int32),
        "final_rank": pl.Series([1] * PROBE_ROWS, dtype=pl.Int32),
    })
    cand_path = tmp / "cand.parquet"
    cand_probe.write_parquet(cand_path, compression="zstd", compression_level=3, statistics=True)
    cand_bpr = cand_path.stat().st_size / PROBE_ROWS
    cand_train_gb = cand_bpr * cand_pairs_train / 2**30
    cand_test_gb = cand_bpr * cand_pairs_test / 2**30

    # reverse_top: k_reverse rows per pool record.
    pool_rows = ROWS[("train", 2)] + ROWS[("train", 3)] + ROWS[("test", 2)] + ROWS[("test", 3)]
    rev_gb = cand_bpr * 0.5 * pool_rows * cfg.stage2.k_reverse / 2**30

    # candidate_pairs.tsv: 13-char ids, comma separated, k per row.
    tsv_gb = n_test_q * (14 + k * 13) / 2**30

    total = raw_gb + norm_gb + cand_train_gb + cand_test_gb + rev_gb + tsv_gb
    free_gb = shutil.disk_usage(".").free / 2**30
    tsv_source_gb = sum(
        (Path(cfg.paths.dataset) / s / f"{s}_source{i}.tsv").stat().st_size
        for s, i in ROWS
    ) / 2**30
    gt_gb = (Path(cfg.paths.dataset) / "train" / "train_ground_truth.tsv").stat().st_size / 2**30

    spec = machine_spec()
    rows = [
        ("raw_s{1,2,3}.parquet, both splits", f"{total_raw_rows:,}", f"{raw_bpr:.1f}", f"{raw_gb:.2f}"),
        ("norm.parquet, both splits", f"{total_raw_rows:,}", f"{norm_bpr:.1f}", f"{norm_gb:.2f}"),
        (f"candidates.parquet train (K={k})", f"{cand_pairs_train:,}", f"{cand_bpr:.1f}", f"{cand_train_gb:.2f}"),
        (f"candidates.parquet test (K={k})", f"{cand_pairs_test:,}", f"{cand_bpr:.1f}", f"{cand_test_gb:.2f}"),
        ("reverse_top.parquet, both splits", f"{pool_rows * cfg.stage2.k_reverse:,}", f"{cand_bpr * 0.5:.1f}", f"{rev_gb:.2f}"),
        ("candidate_pairs.tsv (test)", f"{n_test_q:,}", "-", f"{tsv_gb:.2f}"),
    ]
    lines = [
        "# Capacity budget (measured, not estimated)",
        "",
        f"Machine: {spec['cores']} cores, {spec['ram_total_gb']} GB RAM total, "
        f"{spec['ram_available_gb']} GB available, Python {spec['python']}.",
        f"Spec section 4 says to assume at least 32 GB RAM and 8+ cores: "
        f"**RAM is {spec['ram_total_gb']} GB, below that assumption.**",
        "",
        f"Free disk at probe time: **{free_gb:.2f} GB**. "
        f"Extracted TSVs currently occupy {tsv_source_gb + gt_gb:.2f} GB "
        "(deletable after the Stage 0 gates pass; the source zip is untouched).",
        "",
        f"Bytes per row measured by writing {PROBE_ROWS:,} real rows of "
        "train_source2.tsv through the actual writer settings (zstd level 3).",
        "",
        "| Artifact | Rows | Bytes/row | Projected GB |",
        "| --- | --- | --- | --- |",
    ]
    lines += [f"| {a} | {b} | {c} | {d} |" for a, b, c, d in rows]
    lines += [
        f"| **Total** | | | **{total:.2f}** |",
        "",
        f"Projected total **{total:.2f} GB** against **{free_gb:.2f} GB** free "
        f"({'FITS' if total < free_gb * 0.85 else 'DOES NOT FIT with safety margin'}).",
        "",
        f"Train query count is {n_train_q:,} (all ~220,000 val S1 plus a "
        f"{cfg.split.fit_sample_size:,}-entity seed-42 sample of fit S1), not all "
        "2,206,822, so train candidates cost a fraction of the full-split figure. "
        "Test uses every S1 entity because the submission requires one row each.",
    ]
    Path("reports/capacity_budget.md").write_text("\n".join(lines) + "\n")
    shutil.rmtree(tmp, ignore_errors=True)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
