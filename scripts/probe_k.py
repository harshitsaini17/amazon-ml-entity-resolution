"""Does `k` drive Stage 2 search cost, and does `threshold` prune anything?

Two decision-relevant questions the batch sweep left open.

`k`: sparse_dot_topn computes the sparse product and then selects the top k per row. If
cost is dominated by the product, k is not a runtime lever and only scope reduction is
left. If selection matters, lowering k buys hours. Which it is cannot be reasoned out
from the library's description, so it is measured.

`threshold`: the batch probe reported 100.0% of k*n hits retained at threshold=0.2 with
timing unchanged, which reads equally well as "nothing was below 0.2" or "the argument
was silently ignored". A deliberately absurd threshold settles it: if hits do not fall at
0.9, the knob does nothing and the earlier measurement meant nothing either.

Usage: python -m scripts.probe_k <split> <country> [n_queries] [max_df]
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
from src.io_utils import current_rss_gb
from src.stage2_search import country_frame, pool_matrix_t

SQRT_HALF = np.float32(np.sqrt(0.5))


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    country = sys.argv[2] if len(sys.argv) > 2 else "france"
    n_q = int(sys.argv[3]) if len(sys.argv) > 3 else 5000
    max_df = float(sys.argv[4]) if len(sys.argv) > 4 else 0.1

    cfg = load_config("configs/default.yaml")
    threads = int(cfg.stage2.threads)
    print(f"=== probe_k {split}/{country} n={n_q} max_df={max_df} threads={threads} ===",
          flush=True)

    frame = country_frame(cfg, split, country)
    s1 = frame.filter(pl.col("source") == 1)
    pool = frame.filter(pl.col("source") != 1)
    print(f"s1={s1.height:,} pool={pool.height:,}", flush=True)

    shared = dict(analyzer=cfg.stage2.analyzer, ngram_range=tuple(cfg.stage2.ngram_range),
                  dtype=np.float32, sublinear_tf=True, min_df=cfg.stage2.min_df,
                  max_df=max_df)

    def build(rows: pl.DataFrame, vecs: dict) -> sp.csr_matrix:
        blocks = []
        for field, col in (("name", "name_core"), ("addr", "address_norm")):
            m = normalize(vecs[field].transform(rows.get_column(col).to_list())
                          .astype(np.float32, copy=False), norm="l2", copy=False).tocsr()
            if field == "addr":
                empty = (rows.get_column("addr_tier") == "empty").to_numpy()
                if empty.any():
                    row_of = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
                    m.data[empty[row_of]] = 0
                    m.eliminate_zeros()
            blocks.append(m * SQRT_HALF)
        return sp.hstack(blocks, format="csr", dtype=np.float32)

    vecs = {f: TfidfVectorizer(**shared).fit(frame.get_column(c).to_list())
            for f, c in (("name", "name_core"), ("addr", "address_norm"))}
    pool_t = pool_matrix_t(build(pool, vecs))
    qm = build(s1.head(n_q), vecs)
    print(f"matrices built, rss={current_rss_gb():.2f}GB\n", flush=True)

    print("--- k sweep (no threshold) ---", flush=True)
    for k in (50, 20, 10, 5):
        t = time.perf_counter()
        sim = sp_matmul_topn(qm, pool_t, top_n=k, sort=True, n_threads=threads)
        dt = time.perf_counter() - t
        print(f"k={k:>3}: {dt:7.2f}s -> {dt / n_q * 1e3:6.3f} ms/query  "
              f"hits={sim.nnz:,}", flush=True)
        del sim

    # Does n_threads do anything? 16.5 ms/query of wall time on 12 threads is ~200 ms of
    # CPU for a row with ~29 non-zeros, which is high enough to suspect the kernel is
    # running on one core. A wheel built without OpenMP accepts n_threads and ignores it
    # silently. If 1 and 12 time the same, the ceiling here is ~12x and every projection
    # in reports/stage2_projection.md is wrong by that factor.
    print("\n--- thread scaling at k=50 ---", flush=True)
    base = None
    for nt in (1, 2, 6, 12):
        t = time.perf_counter()
        sim = sp_matmul_topn(qm, pool_t, top_n=50, sort=True, n_threads=nt)
        dt = time.perf_counter() - t
        base = dt if base is None else base
        print(f"n_threads={nt:>3}: {dt:7.2f}s -> {dt / n_q * 1e3:6.3f} ms/query  "
              f"speedup vs 1 thread: {base / dt:4.2f}x  hits={sim.nnz:,}", flush=True)
        del sim

    print("\n--- threshold sanity at k=50 ---", flush=True)
    full = n_q * 50
    for th in (0.3, 0.5, 0.9):
        t = time.perf_counter()
        sim = sp_matmul_topn(qm, pool_t, top_n=50, threshold=th, sort=True,
                             n_threads=threads)
        dt = time.perf_counter() - t
        print(f"threshold={th}: {dt:7.2f}s -> {dt / n_q * 1e3:6.3f} ms/query  "
              f"hits={sim.nnz:,} ({sim.nnz / full:.1%} of k*n)", flush=True)
        del sim
    print("\nIf hits do NOT fall at threshold=0.9, the argument is being ignored and no "
          "threshold measurement in this session means anything.", flush=True)


if __name__ == "__main__":
    main()
