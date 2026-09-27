"""Retrievers R1-R4 (spec section 10).

All search is within one country: a pair split across two country strings is
unreachable here by construction, which is exactly what gate G1.4 measured before we
committed to this design (it came back 100.0000%).

Queries are chunked and each chunk's hits are flushed to a Parquet part immediately,
so peak memory stays near one chunk's similarity block rather than the whole result.
Memory is the binding constraint on this machine: Stage 1 peaked at 9.6 GB against
~10 GB free, and Stage 2 is the heavier stage.
"""
from __future__ import annotations

import gc
import hashlib
import time
from pathlib import Path
from typing import Sequence
from urllib.parse import quote

import numpy as np
import polars as pl
import scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn

from src.io_utils import current_rss_gb, sink_parquet, step, write_parquet
from src.stage2_vectorize import (
    backend_summary,
    fit_country_vectorizers,
    iter_countries,
)

# Retriever ids, in the order the merge prefers them when the same pair is found twice.
RETRIEVERS = ("R1", "R2", "R3", "R4", "R5")

_EMPTY_I = np.empty(0, dtype=np.int64)
_EMPTY_F = np.empty(0, dtype=np.float32)


def pool_matrix_t(pool: sp.csr_matrix) -> sp.csr_matrix:
    """Transpose the pool once per country and hand the CSR result to every chunk.

    `pool.T` is a CSC view; sp_matmul_topn converts it to CSR on every call, so
    transposing inside the chunk loop pays that conversion once per chunk. Verified
    to give bit-identical results to passing `pool.T` directly.
    """
    return pool.T.tocsr()


def _gpu_enabled() -> bool:
    """`BER_GPU=1` routes top-k through CuPy on a CUDA GPU (Kaggle, Colab).

    An environment switch rather than a config key: it changes where the arithmetic
    runs, not what is retrieved, so it must not change the config hash that the merge
    and G2.4 compare. A CPU part and a GPU part of the same config are interchangeable.
    """
    import os
    return os.environ.get("BER_GPU", "0") == "1"


def topk_t(queries: sp.csr_matrix, pool_t: sp.csr_matrix, k: int,
           threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k cosine per query row against an already-transposed pool.

    Inputs must be L2-normalised, so the dot product *is* the cosine. The full
    similarity matrix is never materialised.

    Returns (query row index, pool row index, cosine), ordered by query index
    ascending then cosine descending then pool index ascending. That final ordering is
    imposed here rather than taken from the kernel: sp_matmul_topn returns tied hits in
    descending pool index, which is an implementation detail we should not bake into
    our outputs. Sorting ourselves means a library upgrade cannot quietly reorder
    candidate sets.

    Note what this does *not* control: when more than k pool records tie at the cutoff
    cosine, *which* of them the kernel keeps is the kernel's choice. It is stable
    across thread counts and repeat runs (measured), but it is not ours. Exact-duplicate
    names within one country are the case where that matters.
    """
    n_queries = queries.shape[0]
    n_pool = pool_t.shape[1]
    if n_queries == 0 or n_pool == 0:
        return _EMPTY_I, _EMPTY_I, _EMPTY_F
    if _gpu_enabled():
        from src.gpu_topk import topk_t_gpu
        return topk_t_gpu(queries, pool_t, min(k, n_pool))
    k = min(k, n_pool)
    if n_pool > POOL_BLOCK_COLS:
        return _topk_blocked(queries, pool_t, k)
    sim = sp_matmul_topn(queries, pool_t, top_n=k, sort=True, n_threads=threads).tocoo()
    if sim.nnz == 0:
        return _EMPTY_I, _EMPTY_I, _EMPTY_F
    return _ordered(sim.row.astype(np.int64, copy=False), sim.col.astype(np.int64, copy=False),
                    sim.data.astype(np.float32, copy=False))


def _ordered(row: np.ndarray, col: np.ndarray,
             data: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order hits by query asc, cosine desc, pool index asc (lexsort keys go last-first)."""
    order = np.lexsort((col, -data, row))
    return row[order], col[order], data[order]


def _keep_top(row: np.ndarray, col: np.ndarray, data: np.ndarray,
              k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Order hits as `_ordered` does, then keep the first k per query."""
    row, col, data = _ordered(row, col, data)
    keep = hit_ranks(row) <= k
    return row[keep], col[keep], data[keep]


# The pool is searched in column blocks of this many records. A forward query's
# accumulator spans every pool column, so at 4.7M (india) it misses L3 on nearly every
# touch; at 250k it stays resident and extra threads stop fighting over it. Measured on
# test/india R2, 2,000 queries, k=50: unblocked 1 thread 41.48 ms/query; blocked 250k
# at 6 threads 2.64 ms/query (16x), 100k at 8 threads 2.76, 1M at 4 threads 13.49.
# Top-k scores were identical in every setting; only which record wins an exact tie at
# the k-th cosine can differ, and that choice was already the kernel's (see topk_t).
#
# Module constants rather than config: they change how the arithmetic is scheduled,
# not what is retrieved, so they must not change the config hash (same reasoning as
# BER_GPU). BER_BLOCK_THREADS overrides the thread count on machines with fewer cores.
POOL_BLOCK_COLS = 250_000
BLOCK_THREADS = 6


def _block_threads() -> int:
    import os
    return max(1, int(os.environ.get("BER_BLOCK_THREADS", BLOCK_THREADS)))


def _topk_blocked(queries: sp.csr_matrix, pool_t: sp.csr_matrix,
                  k: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact top-k over a pool too wide for cache: top-k per block, merged as we go.

    The global top-k of a query is contained in the union of its per-block top-k, so
    merging block results and truncating to k is exact up to ties at the cutoff.
    Merging after every block keeps at most 2k hits per query resident.
    """
    threads = _block_threads()
    n_pool = pool_t.shape[1]
    acc = (_EMPTY_I, _EMPTY_I, _EMPTY_F)
    for start in range(0, n_pool, POOL_BLOCK_COLS):
        block = pool_t[:, start:start + POOL_BLOCK_COLS]
        sim = sp_matmul_topn(queries, block, top_n=min(k, block.shape[1]),
                             sort=False, n_threads=threads).tocoo()
        del block
        if sim.nnz == 0:
            continue
        acc = _keep_top(np.concatenate([acc[0], sim.row.astype(np.int64)]),
                        np.concatenate([acc[1], sim.col.astype(np.int64) + start]),
                        np.concatenate([acc[2], sim.data.astype(np.float32)]), k)
    return acc


def topk(queries: sp.csr_matrix, pool: sp.csr_matrix, k: int,
         threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """`topk_t` for a pool that has not been transposed yet.

    Convenience for tests and one-off searches. The per-country loop calls
    `pool_matrix_t` once and then `topk_t` per chunk.
    """
    if queries.shape[0] == 0 or pool.shape[0] == 0:
        return _EMPTY_I, _EMPTY_I, _EMPTY_F
    return topk_t(queries, pool_matrix_t(pool), k, threads)


def hit_ranks(query_idx: np.ndarray) -> np.ndarray:
    """1-based rank of each hit within its query, for input grouped by query.

    1-based so that "rank 1" means the best hit, and so every rank column across
    reverse_top.parquet and candidates.parquet shares one convention: Phase B reads
    both files, and two bases in one dataset is an off-by-one waiting to happen. The
    merge asserts ranks are >= 1 rather than trusting it.

    Ranks are stored so that smaller k and K_total values can be evaluated later from
    the stored ranks, without re-searching. The spec requires searching once at the
    largest k in the tuning grid.
    """
    n = query_idx.shape[0]
    if n == 0:
        return _EMPTY_I
    # Position within the run of equal query indices: absolute position minus the
    # position at which this query's run started.
    starts = np.flatnonzero(np.r_[True, query_idx[1:] != query_idx[:-1]])
    run_start = np.repeat(starts, np.diff(np.r_[starts, n]))
    return np.arange(1, n + 1, dtype=np.int64) - run_start


# --- the per-country loop ------------------------------------------------------

# Columns the loop needs. Loaded per country, not per split: holding one country's
# text is a few hundred MB, holding a split's is several GB.
_LOAD = ["entity_id", "source", "name_core", "address_norm", "addr_tier", "name_norm"]

# Forward retrievers: (id, field, config attribute holding k).
_FORWARD = (("R1", "name", "k_name"), ("R2", "addr", "k_addr"), ("R3", "comb", "k_comb"))


def _md5_hex(values: Sequence[str], prefix: str) -> pl.Series:
    """Stable per-id hash keys.

    md5 in Python rather than Polars' `Expr.hash`, matching Stage 0's split
    assignment. Polars does not promise its hash is stable across versions, and a
    sample that silently changes on a library upgrade would break the spec's
    determinism rule in the least visible way possible: same row counts, different rows.
    """
    return pl.Series([hashlib.md5(f"{prefix}{v}".encode()).hexdigest() for v in values])


def _md5_bucket(values: Sequence[str], prefix: str, modulus: int) -> pl.Series:
    return pl.Series([int(hashlib.md5(f"{prefix}{v}".encode()).hexdigest(), 16) % modulus
                      for v in values])


def search_dir(cfg, split: str) -> Path:
    return Path(cfg.paths.artifacts) / split / "search"


def part_path(cfg, split: str, rid: str, country: str) -> Path:
    """One Parquet part per retriever per country.

    The country goes in the directory name as a Hive-style key. It is url-quoted
    because a country string is arbitrary data: it can contain spaces, slashes or be
    empty, and a raw value would either break the path or collide with another country.
    """
    safe = quote(country, safe="") or "_empty"
    return search_dir(cfg, split) / rid / f"country={safe}" / "part.parquet"


def shard_path(cfg, split: str, rid: str, country: str, shard: int, n_shards: int) -> Path:
    """Where shard `shard` of `n_shards` of one forward part is written.

    Beside the part rather than as it, so nothing downstream can mistake a partial
    result for a finished one: the merge and --resume only ever read part.parquet,
    which exists only once combine_shards has seen every shard.
    """
    return (part_path(cfg, split, rid, country).parent
            / f"shard_{shard:02d}_of_{n_shards:02d}.parquet")


def combine_shards(cfg, split: str) -> dict:
    """Concatenate every complete set of forward shards into its part.parquet.

    A set is complete when all n shards exist under this config; an incomplete set is
    reported and left alone. Queries are disjoint across shards, so concatenating and
    sorting by (s1_id, rank) is exactly the part one unsharded run writes.
    """
    from src.io_utils import read_parquet_metadata
    out: dict = {}
    for d in sorted(p for p in search_dir(cfg, split).glob("*/country=*") if p.is_dir()):
        shards = sorted(d.glob("shard_*_of_*.parquet"))
        if not shards:
            continue
        key = f"{d.parent.name}/{d.name}"
        n = int(shards[0].stem.rsplit("_", 1)[1])
        have = {int(x.stem.split("_")[1]) for x in shards if x.stem.endswith(f"_of_{n:02d}")}
        bad = [x.name for x in shards
               if read_parquet_metadata(x).get("config_hash") != cfg.hash]
        if bad:
            raise ValueError(f"{key}: shards {bad} were written under another config")
        if have != set(range(n)):
            out[key] = f"incomplete: have {sorted(have)} of {n}"
            continue
        meta = read_parquet_metadata(shards[0])
        meta.pop("shard", None)
        frame = pl.concat([pl.read_parquet(x) for x in shards]).sort("s1_id", "rank")
        write_parquet(frame, d / "part.parquet", metadata=meta)
        out[key] = f"combined {n} shards, {frame.height:,} hits"
    return out


def country_frame(cfg, split: str, country: str) -> pl.DataFrame:
    """Every record of one country, S1 and pool together.

    Predicate pushdown means only this country's row groups are read. The frame is
    materialised because the vectorizers need the text as Python lists and the search
    needs positional row indices, neither of which a LazyFrame provides.
    """
    # Filter before projecting: `country` is the filter key and is not in `_LOAD`, so
    # selecting first would project it away and raise ColumnNotFoundError.
    return (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")
            .filter(pl.col("country").fill_null("") == country)
            .select(_LOAD)
            .sort("entity_id")                    # positional indices must be reproducible
            .collect(engine="streaming"))


def query_ids(cfg, split: str, mode: str) -> pl.DataFrame:
    """The S1 entities Stage 2 searches for, as (entity_id, split).

    Train searches all `val` S1 plus a fixed random sample of `split.fit_sample_size`
    `fit` S1 rather than all 2.2M: the machine cannot hold the full run, and Phase B
    needs candidates built by the same code and config as test (H7), not by a different
    code path. Test searches every S1.

    Sampling is by a seeded hash of the entity_id, not by `DataFrame.sample`, so the
    chosen set does not depend on row order or on how many countries came first.
    """
    adir = Path(cfg.paths.artifacts) / split
    if split != "train":
        # No split.parquet outside train: Stage 0 writes it only alongside the ground
        # truth, and there is no fit/val distinction to draw without labels. Every S1
        # record of the split is a query.
        return (pl.scan_parquet(adir / "norm.parquet")
                .filter(pl.col("source") == 1)
                .select("entity_id", pl.lit(split).alias("split"))
                .sort("entity_id")
                .collect(engine="streaming"))

    allocated = pl.read_parquet(adir / "split.parquet")
    val = allocated.filter(pl.col("split") == "val")
    fit = allocated.filter(pl.col("split") == "fit")
    keys = _md5_hex(fit.get_column("entity_id").to_list(), f"{cfg.seed}:fit:")
    fit = (fit.with_columns(keys.alias("_h"))
           .sort("_h", "entity_id")
           .head(int(cfg.split.fit_sample_size))
           .drop("_h"))
    return pl.concat([val, fit]).sort("entity_id")


def _cap_queries(queries: pl.DataFrame, cfg) -> pl.DataFrame:
    """Keep at most `stage2.query_cap_per_country` of one country's queries.

    Selection is by seeded md5 of entity_id, not `DataFrame.sample` and not `head`:
    row order must not decide the sample, and a smaller cap must give a subset of a
    larger one so two runs at different caps stay comparable.

    Reducing queries leaves recall unbiased -- each surviving query still searches the
    whole pool -- and costs submission coverage instead. See configs/default.yaml.
    """
    cap = int(cfg.stage2.query_cap_per_country)
    if cap <= 0 or queries.height <= cap:
        return queries
    keys = _md5_hex(queries.get_column("entity_id").to_list(), f"{cfg.seed}:qcap:")
    return (queries.with_columns(keys.alias("_h"))
            .sort("_h", "entity_id")
            .head(cap)
            .drop("_h")
            .sort("entity_id"))       # positional indices must follow entity order


def _dev_pool_mask(frame: pl.DataFrame, cfg, split: str, query_ids_set: pl.Series) -> pl.Series:
    """Dev-mode pool: the true matches of the sampled queries, plus a seeded 25% of the
    other pool records in the country.

    Keeping the true matches is what makes a dev recall number meaningful at all; the
    25% supplies distractors. Dev recall is still optimistic, because a smaller pool
    means fewer chances to crowd a true match out of the top k. Every dev metrics file
    says so.
    """
    ids = frame.get_column("entity_id")
    keep_true = pl.Series([False] * frame.height)
    links = Path(cfg.paths.artifacts) / split / "gt_links.parquet"
    if links.exists():
        true_ids = (pl.scan_parquet(links)
                    .filter(pl.col("s1_id").is_in(query_ids_set.implode()))
                    .select("match_id").unique().collect(engine="streaming")
                    .get_column("match_id"))
        keep_true = ids.is_in(true_ids.implode())
    cutoff = int(round(float(cfg.dev.pool_sample_frac) * 10_000))
    sampled = _md5_bucket(ids.to_list(), f"{cfg.seed}:pool:", 10_000) < cutoff
    return keep_true | sampled


def _matrix(vecs, field: str, names: list[str], addrs: list[str],
            tiers: list[str]) -> sp.csr_matrix:
    """Build one field's matrix. Only one is ever resident at a time."""
    if field == "name":
        return vecs.transform_name(names)
    if field == "addr":
        return vecs.transform_addr(addrs)
    # Combined. An `empty` address tier must contribute a zero block, not the vector of
    # the empty string.
    return vecs.transform_combined(names, addrs, [t == "empty" for t in tiers])


def _run_forward(rid: str, field: str, k: int, vecs, queries: pl.DataFrame,
                 pool: pl.DataFrame, cfg, split: str, country: str,
                 out_path: Path | None = None) -> dict:
    """S1 -> S2/S3. Queries are chunked; each chunk's hits are flushed immediately."""
    q = queries
    if field == "addr":
        # An S1 with no address has a zero address vector and can only return nothing.
        # Measured as zero rows in both splits, but a split where it is not zero must
        # not spend a search on them.
        q = q.filter(pl.col("addr_tier") != "empty")

    pool_names = pool.get_column("name_core").to_list()
    pool_addrs = pool.get_column("address_norm").to_list()
    pool_tiers = pool.get_column("addr_tier").to_list()
    pool_t = pool_matrix_t(_matrix(vecs, field, pool_names, pool_addrs, pool_tiers))
    del pool_names, pool_addrs, pool_tiers
    gc.collect()

    pool_ids = pool.get_column("entity_id")
    chunk_rows = int(cfg.stage2.query_chunk_rows)
    threads = int(cfg.stage2.threads)
    parts: list[pl.DataFrame] = []
    n_hits = 0
    for start in range(0, q.height, chunk_rows):
        block = q.slice(start, chunk_rows)
        qm = _matrix(vecs, field,
                     block.get_column("name_core").to_list(),
                     block.get_column("address_norm").to_list(),
                     block.get_column("addr_tier").to_list())
        qi, pi, cos = topk_t(qm, pool_t, k, threads)
        del qm
        if len(qi):
            parts.append(pl.DataFrame({
                "s1_id": block.get_column("entity_id").gather(qi),
                "cand_id": pool_ids.gather(pi),
                "cos": cos,
                "rank": hit_ranks(qi).astype(np.int32),
            }))
            n_hits += len(qi)
        gc.collect()

    del pool_t
    gc.collect()
    schema = {"s1_id": pl.String, "cand_id": pl.String, "cos": pl.Float32, "rank": pl.Int32}
    out = (pl.concat(parts) if parts else pl.DataFrame(schema=schema)).sort("s1_id", "rank")
    write_parquet(out, out_path or part_path(cfg, split, rid, country),
                  metadata={"config_hash": cfg.hash, "retriever": rid, "country": country})
    return {"queries": q.height, "hits": n_hits, "k": k}


def _run_reverse(vecs, s1: pl.DataFrame, pool: pl.DataFrame, cfg, split: str,
                 country: str) -> dict:
    """S2/S3 -> S1 (R4).

    Every pool record of the country searches against *all* S1 records of the country,
    not only the query subset: the point of R4 is to reveal each record's likely true
    owner, and an owner outside the query sample still competes for it (H2). The pool
    side is the big one here, so it is the side that gets chunked.
    """
    s1_t = pool_matrix_t(_matrix(vecs, "comb",
                                 s1.get_column("name_core").to_list(),
                                 s1.get_column("address_norm").to_list(),
                                 s1.get_column("addr_tier").to_list()))
    gc.collect()
    s1_ids = s1.get_column("entity_id")
    k = int(cfg.stage2.k_reverse)
    chunk_rows = int(cfg.stage2.query_chunk_rows)
    # Reverse accumulates over the S1 matrix, not the pool, so it is small enough
    # for threads to pay off where they cost the forward direction time.
    threads = int(cfg.stage2.threads_reverse)
    parts: list[pl.DataFrame] = []
    n_hits = 0
    for start in range(0, pool.height, chunk_rows):
        block = pool.slice(start, chunk_rows)
        qm = _matrix(vecs, "comb",
                     block.get_column("name_core").to_list(),
                     block.get_column("address_norm").to_list(),
                     block.get_column("addr_tier").to_list())
        qi, pi, cos = topk_t(qm, s1_t, k, threads)
        del qm
        if len(qi):
            parts.append(pl.DataFrame({
                "cand_id": block.get_column("entity_id").gather(qi),
                "s1_id": s1_ids.gather(pi),
                "cos_comb": cos,
                "rank": hit_ranks(qi).astype(np.int32),
            }))
            n_hits += len(qi)
        gc.collect()

    del s1_t
    gc.collect()
    schema = {"cand_id": pl.String, "s1_id": pl.String, "cos_comb": pl.Float32,
              "rank": pl.Int32}
    out = (pl.concat(parts) if parts else pl.DataFrame(schema=schema)).sort("cand_id", "rank")
    write_parquet(out, part_path(cfg, split, "R4", country),
                  metadata={"config_hash": cfg.hash, "retriever": "R4", "country": country})
    return {"queries": pool.height, "hits": n_hits, "k": k}


def skel_k(cfg) -> int:
    """R5's k; 0 (or no `stage2_skel` section) disables it."""
    sec = cfg.get("stage2_skel", None)
    return int(sec.k) if sec is not None else 0


def _skel_texts(frame: pl.DataFrame) -> list[str]:
    """skeleton(transliterate(name_norm)) per row. name_norm, not name_core: the legal
    suffix ("pvt ltd", "private limited") carries the script-bridging words, and on
    India val the core-name skeleton recovered 55 missed pairs where this recovers 780."""
    from src.translit import skeleton
    col = "name_norm" if "name_norm" in frame.columns else "name_core"
    return [skeleton(x) for x in frame.get_column(col).fill_null("").to_list()]


def _run_skel(queries: pl.DataFrame, pool: pl.DataFrame, cfg, split: str, country: str,
              out_path: Path | None = None) -> dict:
    """R5: S1 -> S2/S3 over word TF-IDF of the name's consonant skeleton.

    R1's char n-grams on name_core miss two kinds of true pair that account for most
    retrieval misses on India val: an Indic-script S2 name against a Latin S1 name, and
    typo'd or reordered names. The skeleton transliterates and drops vowels, so both
    sides land on the same words ("pvt", "sharma"), and word IDF with a max_df cut keeps
    the generic words from swamping the search. Measured on India val over R1+R2+R4:
    +780 of 4,700 missed true pairs at k=20, 16 new candidates per query.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.preprocessing import normalize
    sec = cfg.stage2_skel
    k = int(sec.k)
    pool_sk = _skel_texts(pool)
    q_sk = _skel_texts(queries)
    vec = TfidfVectorizer(min_df=int(sec.min_df), max_df=float(sec.max_df),
                          sublinear_tf=True, dtype=np.float32, token_pattern=r"\S+")
    try:
        vec.fit(q_sk + pool_sk)
    except ValueError:
        # Every word pruned (tiny country): nothing to retrieve with.
        vec = None
    parts: list[pl.DataFrame] = []
    n_hits = 0
    if vec is not None:
        def tx(texts: list[str]) -> sp.csr_matrix:
            return normalize(vec.transform(texts).astype(np.float32), copy=False).tocsr()
        pool_t = pool_matrix_t(tx(pool_sk))
        del pool_sk
        gc.collect()
        pool_ids = pool.get_column("entity_id")
        q_ids = queries.get_column("entity_id")
        chunk_rows = int(cfg.stage2.query_chunk_rows)
        threads = int(cfg.stage2.threads)
        for start in range(0, len(q_sk), chunk_rows):
            qi, pi, cos = topk_t(tx(q_sk[start:start + chunk_rows]), pool_t, k, threads)
            if len(qi):
                parts.append(pl.DataFrame({
                    "s1_id": q_ids.slice(start, chunk_rows).gather(qi),
                    "cand_id": pool_ids.gather(pi),
                    "cos": cos,
                    "rank": hit_ranks(qi).astype(np.int32),
                }))
                n_hits += len(qi)
            gc.collect()
        del pool_t
        gc.collect()
    schema = {"s1_id": pl.String, "cand_id": pl.String, "cos": pl.Float32, "rank": pl.Int32}
    out = (pl.concat(parts) if parts else pl.DataFrame(schema=schema)).sort("s1_id", "rank")
    write_parquet(out, out_path or part_path(cfg, split, "R5", country),
                  metadata={"config_hash": cfg.hash, "retriever": "R5", "country": country})
    return {"queries": queries.height, "hits": n_hits, "k": k}


def _expected_parts(cfg, split: str, country: str) -> list[Path]:
    """Every part a finished search of `country` leaves on disk under this config."""
    rids = [rid for rid, _field, attr in _FORWARD if int(getattr(cfg.stage2, attr)) > 0]
    if skel_k(cfg) > 0:
        rids.append("R5")
    return [part_path(cfg, split, rid, country) for rid in (*rids, "R4")]


def part_is_done(cfg, path: Path) -> bool:
    """A part exists and was written under this config.

    Parts are written atomically at the end of a retriever, so an existing file is a
    finished one. A part from another config does not count: the merge would reject it
    anyway (check_part_provenance), so resuming past it would only move the failure.
    """
    from src.io_utils import read_parquet_metadata
    return path.exists() and read_parquet_metadata(path).get("config_hash") == cfg.hash


def country_is_done(cfg, split: str, country: str) -> bool:
    return all(part_is_done(cfg, p) for p in _expected_parts(cfg, split, country))


def run(cfg, split: str, mode: str, resume: bool = False,
        countries: Sequence[str] | None = None,
        retrievers: Sequence[str] | None = None,
        shard: tuple[int, int] | None = None) -> dict:
    """Stage 2 search: R1-R4 per country, parts on disk, plus reverse_top.parquet.

    `resume` skips a country whose parts are already complete under this config, so a
    run killed after hours continues where it stopped. `countries` restricts the loop to
    the named (normalized) countries, which lets several machines each search a subset
    and pool the parts afterwards. `retrievers` (e.g. ["R2"]) splits one country finer:
    each retriever writes its own part, so machines can run different retrievers of the
    same country and the merge reads whichever parts exist, exactly as if one machine
    had run them all.
    """
    known_rids = [rid for rid, _field, _attr in _FORWARD] + ["R4", "R5"]
    if retrievers is not None:
        unknown = sorted(set(retrievers) - set(known_rids))
        if unknown:
            raise ValueError(f"retrievers {unknown} unknown; known: {known_rids}")
    wanted = set(retrievers) if retrievers is not None else set(known_rids)
    # `shard` = (i, n): run only the i-th of n disjoint slices of the S1 queries, for
    # forward retrievers only. R4 queries the pool, not S1, so it cannot be sliced this
    # way and must be run unsharded (--retrievers R4). combine_shards joins the slices.
    if shard is not None:
        i, n = shard
        if not 0 <= i < n:
            raise ValueError(f"shard {i} of {n}: need 0 <= shard < n")
        if "R4" in wanted:
            raise ValueError("--shard applies to forward retrievers; pass --retrievers "
                             "R1 or R2 (run R4 unsharded on one machine)")
    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash,
                     "countries": {}, "backend_by_country": {}, "skipped_countries": []}
    if mode == "dev":
        metrics["mode_note"] = "dev numbers are optimistic: reduced distractor pool"

    queries_all = query_ids(cfg, split, mode)
    if mode == "dev":
        queries_all = queries_all.head(int(cfg.dev.n_queries))
    metrics["n_query_s1"] = queries_all.height
    metrics["fit_sample_size"] = int(cfg.split.fit_sample_size) if split == "train" else None
    query_set = queries_all.get_column("entity_id")

    all_countries = iter_countries(cfg, split)
    if countries is not None:
        unknown = sorted(set(countries) - set(all_countries))
        if unknown:
            raise ValueError(f"countries {unknown} are not in {split} norm.parquet; "
                             f"known: {all_countries}")
        all_countries = [c for c in all_countries if c in set(countries)]
    for country in all_countries:
        def _target(p: Path) -> Path:
            return (p if shard is None else
                    shard_path(cfg, split, p.parent.parent.name, country, *shard))
        if resume and all(part_is_done(cfg, _target(p))
                          for p in _expected_parts(cfg, split, country)
                          if p.parent.parent.name in wanted):
            print(f"[stage2] resume: {country!r} already searched, skipping", flush=True)
            metrics["skipped_countries"].append(country)
            continue
        with step(f"stage2 search {split} {mode} country={country}"):
            frame = country_frame(cfg, split, country)
            s1 = frame.filter(pl.col("source") == 1)
            pool = frame.filter(pl.col("source") != 1)
            if mode == "dev":
                pool = pool.filter(_dev_pool_mask(pool, cfg, split, query_set))
            queries = s1.filter(pl.col("entity_id").is_in(query_set.implode()))
            n_before_cap = queries.height
            queries = _cap_queries(queries, cfg)
            if shard is not None:
                # Contiguous slices of the entity_id-sorted queries: deterministic, and
                # identical on every machine because norm.parquet is.
                i, n = shard
                size = -(-queries.height // n)
                queries = queries.slice(i * size, size)

            # Fit on S1 and pool of this country together: both sides of a comparison
            # have to live in one vector space.
            #
            # Note the fit uses the *whole* country frame even in dev mode, before the
            # dev pool cut. Two reasons: the IDF weights then match what full mode will
            # use, so a dev cosine is comparable to a full one; and the fit is the
            # memory peak of this stage, so dev is a genuine probe of whether full mode
            # will fit in RAM. It does mean dev does not save time on the fit itself.
            t_fit = time.perf_counter()
            vecs = fit_country_vectorizers(
                frame.get_column("name_core").to_list(),
                frame.get_column("address_norm").to_list(), cfg)
            fit_seconds = round(time.perf_counter() - t_fit, 2)
            metrics["backend_by_country"][country] = backend_summary(vecs)
            del frame
            gc.collect()

            per_country: dict = {"s1_rows": s1.height, "pool_rows": pool.height,
                                 "queries": queries.height,
                                 "queries_before_cap": n_before_cap,
                                 "fit_seconds": fit_seconds,
                                 "fit_rss_gb": round(current_rss_gb(), 2),
                                 "retrievers": {}}
            def _timed(rid: str, fn) -> dict:
                """Wall time per retriever per country, which is what the G2.5 runtime
                projection is computed from. `rss_gb` is the resident size at the end of
                the retriever; the process-lifetime peak is in run_log.md and is not a
                per-step figure."""
                t0 = time.perf_counter()
                out = fn()
                out["seconds"] = round(time.perf_counter() - t0, 2)
                out["rss_gb"] = round(current_rss_gb(), 2)
                return out

            for rid, field, k_attr in _FORWARD:
                k = int(getattr(cfg.stage2, k_attr))
                if k <= 0:
                    # Retriever disabled by config. The retriever is skipped entirely
                    # rather than run with k=0: sp_matmul_topn corrupts the heap at k=0
                    # (munmap_chunk: invalid pointer), and _pair_frame already treats a
                    # missing part as "this retriever contributed nothing".
                    per_country["retrievers"][rid] = {"skipped": "k<=0"}
                    continue
                if rid not in wanted:
                    per_country["retrievers"][rid] = {"skipped": "not in --retrievers"}
                    continue
                target = (part_path(cfg, split, rid, country) if shard is None
                          else shard_path(cfg, split, rid, country, *shard))
                if resume and part_is_done(cfg, target):
                    per_country["retrievers"][rid] = {"skipped": "resume: part exists"}
                    continue
                per_country["retrievers"][rid] = _timed(
                    rid, lambda rid=rid, field=field, k=k, target=target: _run_forward(
                        rid, field, k, vecs, queries, pool, cfg, split, country, target))
            skel_target = (part_path(cfg, split, "R5", country) if shard is None
                           else shard_path(cfg, split, "R5", country, *shard))
            if skel_k(cfg) <= 0:
                per_country["retrievers"]["R5"] = {"skipped": "k<=0"}
            elif "R5" not in wanted:
                per_country["retrievers"]["R5"] = {"skipped": "not in --retrievers"}
            elif resume and part_is_done(cfg, skel_target):
                per_country["retrievers"]["R5"] = {"skipped": "resume: part exists"}
            else:
                per_country["retrievers"]["R5"] = _timed(
                    "R5", lambda: _run_skel(queries, pool, cfg, split, country, skel_target))
            if "R4" not in wanted:
                per_country["retrievers"]["R4"] = {"skipped": "not in --retrievers"}
            elif resume and part_is_done(cfg, part_path(cfg, split, "R4", country)):
                per_country["retrievers"]["R4"] = {"skipped": "resume: part exists"}
            else:
                per_country["retrievers"]["R4"] = _timed(
                    "R4", lambda: _run_reverse(vecs, s1, pool, cfg, split, country))

            metrics["countries"][country] = per_country
            del vecs, s1, pool, queries
            gc.collect()

    # reverse_top.parquet is a frozen contract, so the per-country R4 parts are
    # concatenated into the single file the spec names. Streamed: the parts together
    # are ~100M rows.
    r4_parts = sorted(str(p) for p in
                      (search_dir(cfg, split) / "R4").glob("country=*/part.parquet"))
    if not r4_parts:
        # A machine given only forward retrievers (--retrievers R1) has no R4 parts yet.
        # The machine that pools the parts rebuilds this file on its next stage 2 run.
        metrics["reverse_top"] = "skipped: no R4 parts"
        return metrics
    rev = pl.scan_parquet(r4_parts)
    sink_parquet(rev.select("cand_id", "s1_id", "cos_comb", "rank").sort("cand_id", "rank"),
                 Path(cfg.paths.artifacts) / split / "reverse_top.parquet",
                 metadata={"config_hash": cfg.hash, "stage": "2", "split": split,
                           "mode": mode})
    return metrics
