"""Measure Stage 2 search cost at FULL pool size, for the G2.5 runtime projection.

Why not project from a dev run: dev shrinks the pool to 25%, and search cost is driven
by how many pool records share an n-gram with the query. A dev second therefore does
not scale to a full second by any fixed factor.

This measures a small number of queries against the *full* pool instead. Chunked search
makes that sound in the query dimension: every chunk is independent of every other, so
per-query cost times query count is a projection rather than an extrapolation. The
pool dimension is the one that cannot be sampled, so it is never sampled here.

Usage: python -m scripts.calibrate_stage2 <split> <country> [n_queries] [max_df]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import load_config
from src.io_utils import available_ram_gb, current_rss_gb
from src.stage2_search import country_frame, pool_matrix_t, topk_t

SQRT_HALF = np.float32(np.sqrt(0.5))


def _norm(m):
    return normalize(m.astype(np.float32, copy=False), norm="l2", copy=False).tocsr()


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    country = sys.argv[2] if len(sys.argv) > 2 else "india"
    n_q = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    max_df = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0

    cfg = load_config("configs/default.yaml")
    print(f"=== calibrate {split}/{country} n_queries={n_q} max_df={max_df} ===")
    print(f"available RAM: {available_ram_gb():.2f} GB")

    t0 = time.perf_counter()
    frame = country_frame(cfg, split, country)
    s1 = frame.filter(pl.col("source") == 1)
    pool = frame.filter(pl.col("source") != 1)
    print(f"load {time.perf_counter() - t0:.1f}s  s1={s1.height:,}  pool={pool.height:,}  "
          f"rss={current_rss_gb():.2f}GB", flush=True)

    shared = dict(analyzer=cfg.stage2.analyzer, ngram_range=tuple(cfg.stage2.ngram_range),
                  dtype=np.float32, sublinear_tf=True, min_df=cfg.stage2.min_df)
    if max_df < 1.0:
        shared["max_df"] = max_df       # prune near-zero-IDF n-grams

    vecs, texts = {}, {"name": frame.get_column("name_core").to_list(),
                       "addr": frame.get_column("address_norm").to_list()}
    fit_seconds = 0.0
    for field in ("name", "addr"):
        t = time.perf_counter()
        vecs[field] = TfidfVectorizer(**shared).fit(texts[field])
        dt = time.perf_counter() - t
        fit_seconds += dt
        print(f"fit {field}: {dt:.1f}s vocab={len(vecs[field].vocabulary_):,} "
              f"rss={current_rss_gb():.2f}GB", flush=True)

    def mat(field: str, rows: pl.DataFrame) -> "object":
        col = "name_core" if field == "name" else "address_norm"
        m = _norm(vecs[field].transform(rows.get_column(col).to_list()))
        if field == "addr":                      # empty tier -> zero row
            empty = (rows.get_column("addr_tier") == "empty").to_numpy()
            if empty.any():
                row_of = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
                m.data[empty[row_of]] = 0
                m.eliminate_zeros()
        return m

    def comb(rows: pl.DataFrame):
        import scipy.sparse as sp
        return sp.hstack([mat("name", rows) * SQRT_HALF, mat("addr", rows) * SQRT_HALF],
                         format="csr", dtype=np.float32)

    threads = int(cfg.stage2.threads)
    per_query: dict[str, float] = {}
    build_seconds: dict[str, float] = {}

    # R1, R2, R3: S1 -> pool. R4: pool -> S1 (target is the S1 matrix, so its cost per
    # query is set by S1 size, not pool size).
    plan = [("R1", "name", int(cfg.stage2.k_name), s1, pool),
            ("R2", "addr", int(cfg.stage2.k_addr), s1, pool),
            ("R3", "comb", int(cfg.stage2.k_comb), s1, pool),
            ("R4", "comb", int(cfg.stage2.k_reverse), pool, s1)]

    for rid, field, k, q_rows, t_rows in plan:
        t = time.perf_counter()
        target = comb(t_rows) if field == "comb" else mat(field, t_rows)
        nnz = target.nnz / max(target.shape[0], 1)
        target_t = pool_matrix_t(target)
        build_seconds[rid] = time.perf_counter() - t
        block = q_rows.head(n_q)
        qm = comb(block) if field == "comb" else mat(field, block)
        t = time.perf_counter()
        # R4 is the reverse direction and takes the reverse thread count, so the
        # calibration measures the setting production will actually use.
        qi, _pi, _cos = topk_t(qm, target_t, k,
                               int(cfg.stage2.threads_reverse) if rid == "R4" else threads)
        dt = time.perf_counter() - t
        per_query[rid] = dt / max(block.height, 1)
        print(f"{rid} ({field}, k={k}): target nnz/row={nnz:.1f} build={build_seconds[rid]:.1f}s "
              f"search={dt:.2f}s/{block.height}q -> {per_query[rid] * 1e3:.2f} ms/query "
              f"hits={len(qi):,} rss={current_rss_gb():.2f}GB", flush=True)
        del target, target_t, qm

    # Project this country. Train queries a capped S1 sample; test queries every S1.
    if split == "train":
        share = s1.height / 2_206_821
        n_fwd = int(round(620_004 * share))
    else:
        n_fwd = s1.height
    fwd = sum(per_query[r] for r in ("R1", "R2", "R3")) * n_fwd
    rev = per_query["R4"] * pool.height
    build = sum(build_seconds.values())
    total = fit_seconds + build + fwd + rev
    print(f"\n--- projection for {split}/{country} ---")
    print(f"forward queries: {n_fwd:,}  R1+R2+R3: {fwd / 3600:.2f} h")
    print(f"R4 over {pool.height:,} pool records: {rev / 3600:.2f} h")
    print(f"fit {fit_seconds / 60:.1f} min + matrix builds {build / 60:.1f} min")
    print(f"TOTAL {total / 3600:.2f} h for {split}/{country}")


if __name__ == "__main__":
    main()
