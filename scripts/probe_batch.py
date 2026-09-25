"""Measure how Stage 2 search cost varies with query-batch size and threshold.

Why this exists: `scripts/calibrate_stage2.py` timed 200-query batches, but
`stage2.query_chunk_rows` is 100,000. `sp_matmul_topn` parallelises across query rows,
so a 200-row batch gives each of 12 threads ~17 rows and pays thread setup and load
imbalance on every call. If per-query cost falls with batch size, every projection
derived from 200-query batches is pessimistic by that factor, and the G2.5 verdict
changes without any change to what the kernel computes.

Batches are nested prefixes of the same query block, not disjoint slices, so the
comparison is "these 200 queries alone vs. the same 200 inside a larger batch". That
isolates amortisation from query-difficulty variance, at the cost of letting later runs
benefit from a warm pool matrix -- which is the production case anyway, since the pool
matrix is built once per country and reused by every chunk.

The threshold sweep is separate and NOT a free win: `sp_matmul_topn`'s threshold prunes
pairs inside the kernel, so a true match below it is never retrieved. Its recall cost
has to be measured against val ground truth in Task 12 before any threshold is adopted.
This only measures what it would buy.

Usage: python -m scripts.probe_batch <split> <country> <field> [max_df] [batches] [thresholds]
  field: name | addr | comb
  batches: comma-separated, default 200,1000,5000,20000
  thresholds: comma-separated, default 0 (applied at the largest batch only)
"""
from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize
from sparse_dot_topn import sp_matmul_topn

from src.config import load_config
from src.io_utils import available_ram_gb, current_rss_gb
from src.stage2_search import country_frame, pool_matrix_t

SQRT_HALF = np.float32(np.sqrt(0.5))


def _norm(m: sp.spmatrix) -> sp.csr_matrix:
    return normalize(m.astype(np.float32, copy=False), norm="l2", copy=False).tocsr()


def _field_matrix(vecs: dict, field: str, rows: pl.DataFrame) -> sp.csr_matrix:
    """Mirror src.stage2_vectorize: L2-normalise, zero empty-address rows, hstack."""
    if field == "comb":
        return sp.hstack([_field_matrix(vecs, "name", rows) * SQRT_HALF,
                          _field_matrix(vecs, "addr", rows) * SQRT_HALF],
                         format="csr", dtype=np.float32)
    col = "name_core" if field == "name" else "address_norm"
    m = _norm(vecs[field].transform(rows.get_column(col).to_list()))
    if field == "addr":
        empty = (rows.get_column("addr_tier") == "empty").to_numpy()
        if empty.any():
            row_of = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
            m.data[empty[row_of]] = 0
            m.eliminate_zeros()
    return m


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    country = sys.argv[2] if len(sys.argv) > 2 else "france"
    field = sys.argv[3] if len(sys.argv) > 3 else "comb"
    max_df = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
    batches = [int(x) for x in (sys.argv[5] if len(sys.argv) > 5 else "200,1000,5000,20000").split(",")]
    thresholds = [float(x) for x in (sys.argv[6] if len(sys.argv) > 6 else "0").split(",")]

    cfg = load_config("configs/default.yaml")
    k = int({"name": cfg.stage2.k_name, "addr": cfg.stage2.k_addr,
             "comb": cfg.stage2.k_comb}[field])
    threads = int(cfg.stage2.threads)
    print(f"=== probe {split}/{country} field={field} k={k} max_df={max_df} "
          f"threads={threads} ===")
    print(f"available RAM: {available_ram_gb():.2f} GB", flush=True)

    frame = country_frame(cfg, split, country)
    s1 = frame.filter(pl.col("source") == 1)
    pool = frame.filter(pl.col("source") != 1)
    print(f"s1={s1.height:,}  pool={pool.height:,}", flush=True)

    shared = dict(analyzer=cfg.stage2.analyzer, ngram_range=tuple(cfg.stage2.ngram_range),
                  dtype=np.float32, sublinear_tf=True, min_df=cfg.stage2.min_df)
    if max_df < 1.0:
        shared["max_df"] = max_df
    vecs = {f: TfidfVectorizer(**shared).fit(frame.get_column(c).to_list())
            for f, c in (("name", "name_core"), ("addr", "address_norm"))}

    target_t = pool_matrix_t(_field_matrix(vecs, field, pool))
    print(f"pool matrix built, rss={current_rss_gb():.2f}GB", flush=True)

    biggest = max(batches)
    qm_all = _field_matrix(vecs, field, s1.head(biggest))
    top_n = min(k, pool.height)

    print("\n--- batch size sweep (threshold=0) ---", flush=True)
    base: float | None = None
    for n in batches:
        qm = qm_all[:n]
        t = time.perf_counter()
        sim = sp_matmul_topn(qm, target_t, top_n=top_n, sort=True, n_threads=threads)
        dt = time.perf_counter() - t
        ms = dt / n * 1e3
        base = ms if base is None else base
        print(f"n={n:>6,}: {dt:7.2f}s -> {ms:6.3f} ms/query  "
              f"({base / ms:4.2f}x vs n={batches[0]})  hits={sim.nnz:,} "
              f"rss={current_rss_gb():.2f}GB", flush=True)
        del sim

    nz = [t for t in thresholds if t > 0]
    if nz:
        print(f"\n--- threshold sweep at n={biggest:,} ---", flush=True)
        qm = qm_all
        for th in nz:
            t = time.perf_counter()
            sim = sp_matmul_topn(qm, target_t, top_n=top_n, threshold=th, sort=True,
                                 n_threads=threads)
            dt = time.perf_counter() - t
            full = biggest * top_n
            print(f"threshold={th}: {dt:7.2f}s -> {dt / biggest * 1e3:6.3f} ms/query  "
                  f"hits={sim.nnz:,} ({sim.nnz / full:.1%} of k*n; the rest fell below "
                  f"the threshold and would NOT be retrieved)", flush=True)
            del sim


if __name__ == "__main__":
    main()
