"""Merge retriever hits into `candidates.parquet` and cap to K_total (spec section 9).

This is where recall is capped: a true pair dropped here cannot be recovered by any
later stage, so the cap protects the top of each retriever rather than trusting a
single combined score.

`cos_comb` is *recomputed* here rather than read from R3. R3 stores the raw dot product
of two combined vectors, which is 0.5*(cos_name + cos_addr) when both fields are
present but only 0.5*cos_name when the address is empty -- a ceiling of 0.5 that would
penalise every address-less entity. Those pairs fall back to cos_name
(`stage2.empty_addr_comb_fallback`), so the number that drives ranking has to be
derived from the two field cosines, not inherited from a retriever.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from urllib.parse import quote

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.io_utils import step, write_parquet
from src.stage2_search import country_frame, part_path, query_ids
from src.stage2_vectorize import fit_country_vectorizers, iter_countries

# Frozen contract. Phase B keys features.parquet on (s1_id, cand_id) and reads these
# columns, so names and order are stable.
CANDIDATE_COLUMNS = [
    "s1_id", "cand_id", "cand_source", "country",
    "cos_name", "cos_addr", "cos_comb",
    "rank_r1", "rank_r2", "rank_r3", "hit_r4", "rev_rank", "final_rank",
]

_RANK_COLS = ("rank_r1", "rank_r2", "rank_r3")
# Ordering used for every cap and for final_rank. cand_id breaks cosine ties so the
# candidate set does not depend on row order: without it a re-run reorders the fill.
_ORDER = ("cos_comb", "cand_id")
_DESCENDING = (True, False)


def combine_cosines(df: pl.DataFrame | pl.LazyFrame, cfg) -> pl.Series | pl.Expr:
    """cos_comb from the two field cosines.

    The mean of the two, except that a pair whose address is empty uses the name cosine
    alone. An empty address is a zero vector, so its contribution to a combined cosine
    is not "no evidence" but "evidence of dissimilarity", which is wrong: the address
    is unknown, not different.
    """
    fallback = str(cfg.stage2.empty_addr_comb_fallback)
    mean = (pl.col("cos_name") + pl.col("cos_addr")) / 2.0
    expr = (pl.when(pl.col("addr_empty")).then(pl.col("cos_name")).otherwise(mean)
            if fallback == "name" else mean).cast(pl.Float32).alias("cos_comb")
    if isinstance(df, pl.LazyFrame):
        return expr
    return df.select(expr).to_series()


def _validate_ranks(hits: pl.DataFrame) -> None:
    """Retrievers emit 1-based ranks; `rank <= keep_top_per_retriever` assumes it.

    A 0-based part would protect keep_top + 1 candidates per retriever and quietly
    widen every candidate list, so it fails loudly here instead.
    """
    for col in _RANK_COLS + ("rev_rank",):
        if col in hits.columns and hits.height:
            smallest = hits.get_column(col).min()
            if smallest is not None and smallest < 1:
                raise ValueError(
                    f"{col} has a rank of {smallest}: ranks must be 1-based "
                    f"(rank 1 is the best hit)")


def merge_candidates(hits: pl.DataFrame, cfg) -> pl.DataFrame:
    """Deduplicate, protect, cap and rank one or more S1 entities' hits.

    `hits` carries one row per (retriever, pair) with that retriever's rank set and the
    others null. Pairs found by several retrievers are unioned, keeping every
    retriever's rank: the provenance is what lets Phase B re-evaluate smaller k values
    from stored ranks instead of searching again.
    """
    _validate_ranks(hits)
    keep_top = int(cfg.stage2.keep_top_per_retriever)
    k_total = int(cfg.stage2.k_total)
    hard_cap = int(cfg.stage2.hard_cap)

    if not hits.height:
        schema = {c: t for c, t in zip(hits.columns, hits.dtypes)}
        schema["final_rank"] = pl.Int32
        return pl.DataFrame(schema=schema).select(CANDIDATE_COLUMNS)

    # One row per pair. min() over ranks ignores nulls, so a pair found by R1 at rank 4
    # and R2 at rank 9 keeps both; cosines are identical across a pair's rows, so first()
    # is exact rather than a choice.
    merged = (hits.group_by("s1_id", "cand_id")
              .agg(pl.col("cand_source").first(), pl.col("country").first(),
                   pl.col("cos_name").first(), pl.col("cos_addr").first(),
                   pl.col("cos_comb").first(),
                   *[pl.col(c).min() for c in _RANK_COLS],
                   pl.col("hit_r4").any(), pl.col("rev_rank").min()))

    # Protected: the top keep_top of each forward retriever by that retriever's own
    # rank, and every R4 hit. R4 is protected whatever its cosine, because its purpose
    # is to surface a record's likely owner even when the forward search ranked it low
    # (H2) -- capping it by cosine would discard exactly the evidence it was run for.
    protected = pl.any_horizontal(
        *[pl.col(c).is_not_null() & (pl.col(c) <= keep_top) for c in _RANK_COLS],
        pl.col("hit_r4"),
    )
    ranked = (merged.with_columns(_protected=protected)
              .sort(*_ORDER, descending=list(_DESCENDING))
              # Position among the unprotected pairs of this S1, best cosine first.
              .with_columns(_fill_pos=(~pl.col("_protected")).cum_sum().over("s1_id")))

    # A protected pair is kept regardless; unprotected pairs fill the list up to
    # k_total. Protection can push an S1 past k_total, which G2.3 allows and hard_cap
    # bounds.
    n_protected = pl.col("_protected").sum().over("s1_id")
    kept = (ranked.filter(pl.col("_protected")
                          | (pl.col("_fill_pos") <= (k_total - n_protected)))
            # hard_cap is the last word, and applies to protected pairs too: an S1 with
            # more R4 hits than the cap still has to fit the documented maximum.
            .with_columns(_pos=pl.int_range(pl.len(), dtype=pl.Int32).over("s1_id") + 1)
            .filter(pl.col("_pos") <= hard_cap))

    return (kept.with_columns(final_rank=pl.col("_pos"))
            .drop("_protected", "_fill_pos", "_pos")
            .sort("s1_id", "final_rank")
            .select(CANDIDATE_COLUMNS))


# --- parts on disk -> candidates.parquet ---------------------------------------

# Long-frame schema fed to merge_candidates: one row per (retriever, pair).
_LONG_RANKS = {"R1": "rank_r1", "R2": "rank_r2", "R3": "rank_r3", "R4": "rev_rank"}


def candidates_dir(cfg, split: str) -> Path:
    """`candidates.parquet` is a Hive-partitioned directory, not a single file.

    The frozen contract fixes the name and the columns, not the physical layout, and
    per-country partitions are what let the writer stream: a single file would have to
    hold every country's rows at once, and test alone is ~170M candidate rows.
    """
    return Path(cfg.paths.artifacts) / split / "candidates.parquet"


def _pair_frame(cfg, split: str, country: str, s1_lo: str, s1_hi: str) -> pl.DataFrame:
    """Every (s1_id, cand_id) any retriever returned for S1 ids in [s1_lo, s1_hi].

    Parts are sorted by s1_id, so the range filter prunes row groups by their Parquet
    statistics instead of reading the whole part. Ranks arrive pivoted into one column
    per retriever with nulls elsewhere; merge_candidates coalesces them.
    """
    frames: list[pl.LazyFrame] = []
    for rid, rank_col in _LONG_RANKS.items():
        path = part_path(cfg, split, rid, country)
        if not path.exists():
            continue
        lf = (pl.scan_parquet(path)
              # pl.lit: a bare Python string in an expression is parsed as a COLUMN
              # name, so is_between(s1_lo, s1_hi) would look for a column called
              # "S1-...". Fails loudly here, but the same slip in a filter that happens
              # to name a real column would silently filter on the wrong thing.
              .filter(pl.col("s1_id").is_between(pl.lit(s1_lo), pl.lit(s1_hi)))
              .select("s1_id", "cand_id",
                      pl.col("rank").cast(pl.Int32).alias(rank_col),
                      pl.lit(rid == "R4").alias("hit_r4")))
        for other in _LONG_RANKS.values():
            if other != rank_col:
                lf = lf.with_columns(pl.lit(None, dtype=pl.Int32).alias(other))
        frames.append(lf.select("s1_id", "cand_id", "hit_r4", *_LONG_RANKS.values()))
    if not frames:
        return pl.DataFrame(schema={"s1_id": pl.String, "cand_id": pl.String,
                                    "hit_r4": pl.Boolean,
                                    **{c: pl.Int32 for c in _LONG_RANKS.values()}})
    return (pl.concat(frames)
            .group_by("s1_id", "cand_id")
            .agg(pl.col("hit_r4").any(),
                 *[pl.col(c).min() for c in _LONG_RANKS.values()])
            .collect(engine="streaming"))


def _rowwise_cos(matrix: sp.csr_matrix, left: np.ndarray, right: np.ndarray,
                 block: int) -> np.ndarray:
    """Cosine of each (left[i], right[i]) row pair, in blocks.

    The rows are already L2-normalised, so the elementwise product summed across the
    row *is* the cosine. Done pairwise rather than as a matrix product: we need one
    value per candidate pair, and `left @ right.T` would compute a full block-by-block
    similarity matrix to read only its diagonal.
    """
    out = np.zeros(left.shape[0], dtype=np.float32)
    for start in range(0, left.shape[0], block):
        end = min(start + block, left.shape[0])
        a = matrix[left[start:end]]
        b = matrix[right[start:end]]
        out[start:end] = np.asarray(a.multiply(b).sum(axis=1), dtype=np.float32).ravel()
    return out


def _with_cosines(pairs: pl.DataFrame, frame: pl.DataFrame, vecs, cfg,
                  country: str) -> pl.DataFrame:
    """Attach cos_name, cos_addr and cos_comb to every pair.

    Computed for *every* kept pair, including pairs a given retriever never returned:
    the spec requires it so that smaller K_total values can be re-evaluated later
    without searching again, and the cap itself needs a cos_comb for pairs that only
    R2 or R4 surfaced.

    cos_comb is derived here rather than taken from R3's stored dot product. See the
    module docstring: R3's value is capped at 0.5*cos_name when the address is empty.
    """
    if not pairs.height:
        return pairs.with_columns(cos_name=pl.lit(None, dtype=pl.Float32),
                                  cos_addr=pl.lit(None, dtype=pl.Float32),
                                  cos_comb=pl.lit(None, dtype=pl.Float32),
                                  cand_source=pl.lit(None, dtype=pl.Int8),
                                  country=pl.lit(country, dtype=pl.String))
    # `country` comes from the loop variable, not from a column: the frame is one
    # country by construction, and carrying 7.5M copies of one string would cost real
    # memory in the stage that has least to spare.
    index = frame.select("entity_id", "source", "addr_tier").with_row_index("_row")
    joined = (pairs
              .join(index.select(pl.col("entity_id").alias("s1_id"),
                                 pl.col("_row").alias("_s1_row"),
                                 pl.col("addr_tier").alias("_s1_tier")),
                    on="s1_id", how="inner")
              .join(index.select(pl.col("entity_id").alias("cand_id"),
                                 pl.col("_row").alias("_cand_row"),
                                 pl.col("source").alias("cand_source"),
                                 pl.col("addr_tier").alias("_cand_tier")),
                    on="cand_id", how="inner")
              .with_columns(country=pl.lit(country, dtype=pl.String))
              .sort("s1_id", "cand_id"))            # deterministic block boundaries

    names = frame.get_column("name_core").to_list()
    addrs = frame.get_column("address_norm").to_list()
    tiers = frame.get_column("addr_tier").to_list()
    left = joined.get_column("_s1_row").to_numpy()
    right = joined.get_column("_cand_row").to_numpy()
    block = int(cfg.stage2.query_chunk_rows)

    name_m = vecs.transform_name(names)
    cos_name = _rowwise_cos(name_m, left, right, block)
    del name_m
    # An `empty` tier contributes a zero vector, exactly as the search did: same
    # method, so cos_addr here cannot disagree with what the search ranked by.
    addr_m = vecs.transform_addr_masked(addrs, [t == "empty" for t in tiers])
    cos_addr = _rowwise_cos(addr_m, left, right, block)
    del addr_m

    out = joined.with_columns(
        cos_name=pl.Series(cos_name, dtype=pl.Float32),
        cos_addr=pl.Series(cos_addr, dtype=pl.Float32),
        # Either side empty: an unknown address is not a dissimilar one (user fix #7).
        addr_empty=(pl.col("_s1_tier") == "empty") | (pl.col("_cand_tier") == "empty"),
    )
    return (out.with_columns(combine_cosines(out, cfg))
            .drop("_s1_row", "_cand_row", "_s1_tier", "_cand_tier", "addr_empty"))


def run(cfg, split: str, mode: str) -> dict:
    """Merge the per-retriever parts into `candidates.parquet`."""
    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash,
                     "countries": {}}
    if mode == "dev":
        metrics["mode_note"] = "dev numbers are optimistic: reduced distractor pool"

    queries = query_ids(cfg, split, mode)
    if mode == "dev":
        queries = queries.head(int(cfg.dev.n_queries))
    query_set = set(queries.get_column("entity_id").to_list())
    metrics["n_query_s1"] = len(query_set)

    target = candidates_dir(cfg, split)
    # A stale partition from an earlier run would be read back as if it belonged to this
    # one: same file name, different config or mode. Clear the whole directory.
    if target.exists():
        shutil.rmtree(target)

    chunk = int(cfg.stage2.query_chunk_rows)
    total = 0
    for country in iter_countries(cfg, split):
        with step(f"stage2 merge {split} {mode} country={country}"):
            frame = country_frame(cfg, split, country)
            vecs = fit_country_vectorizers(frame.get_column("name_core").to_list(),
                                           frame.get_column("address_norm").to_list(), cfg)
            # Only this country's queries, in sorted blocks, so a part's row groups can
            # be pruned by their s1_id statistics.
            country_queries = (frame.filter(pl.col("source") == 1)
                               .filter(pl.col("entity_id").is_in(
                                   pl.Series(sorted(query_set)).implode()))
                               .get_column("entity_id").sort())
            parts: list[pl.DataFrame] = []
            kept = 0
            for start in range(0, country_queries.len(), chunk):
                block_ids = country_queries.slice(start, chunk)
                pairs = _pair_frame(cfg, split, country,
                                    block_ids.item(0), block_ids.item(-1))
                # R4 reaches every S1 of the country, including entities outside the
                # query set; those belong in reverse_top.parquet, not in a candidate
                # list nobody asked for (G2.1 is judged over the queries).
                pairs = pairs.filter(pl.col("s1_id").is_in(block_ids.implode()))
                if not pairs.height:
                    continue
                merged = merge_candidates(
                    _with_cosines(pairs, frame, vecs, cfg, country), cfg)
                parts.append(merged)
                kept += merged.height

            out = (pl.concat(parts) if parts
                   else pl.DataFrame(schema={c: t for c, t in zip(
                       CANDIDATE_COLUMNS,
                       [pl.String, pl.String, pl.Int8, pl.String, pl.Float32, pl.Float32,
                        pl.Float32, pl.Int32, pl.Int32, pl.Int32, pl.Boolean, pl.Int32,
                        pl.Int32])}))
            safe = quote(country, safe="") or "_empty"
            write_parquet(out.sort("s1_id", "final_rank"),
                          target / f"country={safe}" / "part.parquet",
                          metadata={"config_hash": cfg.hash, "stage": "2",
                                    "split": split, "mode": mode, "country": country})
            metrics["countries"][country] = {
                "queries": country_queries.len(), "candidates": kept,
                "mean_per_s1": round(kept / max(country_queries.len(), 1), 2)}
            total += kept
            del frame, vecs, parts, out

    metrics["candidates"] = total
    metrics["mean_per_s1"] = round(total / max(len(query_set), 1), 2)
    if split == "test":
        metrics["tsv"] = write_candidate_tsv(cfg, split)
    return metrics


def write_candidate_tsv(cfg, split: str) -> dict:
    """`output/candidate_pairs.tsv`: one row per S1 of the split, best candidate first.

    Every S1 gets a row even with no candidates, which the validator requires ("empty =
    no match"). Tab-separated with a comma-joined list and no spaces or quotes.
    """
    out_dir = Path(cfg.paths.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "candidate_pairs.tsv"

    all_s1 = (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")
              .filter(pl.col("source") == 1).select("entity_id").sort("entity_id"))
    lists = (pl.scan_parquet(candidates_dir(cfg, split) / "**/part.parquet")
             .sort("s1_id", "final_rank")
             .group_by("s1_id", maintain_order=True)
             .agg(pl.col("cand_id").str.join(","))
             .rename({"s1_id": "entity_id"}))
    frame = (all_s1.join(lists, on="entity_id", how="left")
             .select(pl.col("entity_id").alias("source1_entity_id"),
                     pl.col("cand_id").fill_null("").alias("candidate_entity_ids"))
             .sort("source1_entity_id")
             .collect(engine="streaming"))
    frame.write_csv(path, separator="\t")
    non_empty = int((frame.get_column("candidate_entity_ids").str.len_chars() > 0).sum())
    return {"path": str(path), "rows": frame.height, "non_empty": non_empty}
