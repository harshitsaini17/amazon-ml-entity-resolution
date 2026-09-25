"""What does max_df pruning COST in retrieval terms, per field?

The earlier probes measured when pruning *breaks* (a query returning fewer than k hits).
That is a crash test, not a recall measurement: pruning can keep returning k hits while
quietly returning different, worse ones. Test has no labels, so recall against truth
cannot be measured here -- but agreement with the UNPRUNED ranking can, and that is the
right proxy. The unpruned top-k is what the pipeline would have retrieved with the config
as committed, so overlap@k is the fraction of that behaviour pruning preserves.

Per field, because the two have different distributions and one shared knob is a guess:
addresses generate the near-zero-IDF fragments (" ro", "oad") that destroy sparsity,
while names are shorter and their trigrams rarer. If addr tolerates harder pruning than
name, a per-field setting buys time that a single max_df cannot.

Reported per (field, max_df):
  overlap@k     mean |pruned_topk AND baseline_topk| / k   -- retrieval agreement
  top1_same     fraction of queries whose best hit is unchanged
  empty         queries returning nothing at all
  ms/query      the reason we are doing this

Usage: python -m scripts.probe_prune <split> <country> [n_queries] [k]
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
from src.stage2_search import country_frame, pool_matrix_t

FIELDS = (("name", "name_core"), ("addr", "address_norm"))
GRID = (1.0, 0.3, 0.1, 0.05, 0.03, 0.02, 0.01)


def _topk_sets(qm: sp.csr_matrix, pool_t: sp.csr_matrix, k: int,
               threads: int) -> tuple[list[set[int]], list[int | None], float]:
    t = time.perf_counter()
    sim = sp_matmul_topn(qm, pool_t, top_n=k, sort=True, n_threads=threads)
    seconds = time.perf_counter() - t
    sets: list[set[int]] = []
    best: list[int | None] = []
    indptr, indices, data = sim.indptr, sim.indices, sim.data
    for r in range(sim.shape[0]):
        lo, hi = indptr[r], indptr[r + 1]
        cols = indices[lo:hi]
        sets.append(set(cols.tolist()))
        # sort=True orders by descending similarity, so the first entry is the best hit.
        best.append(int(cols[0]) if hi > lo else None)
    return sets, best, seconds


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "test"
    country = sys.argv[2] if len(sys.argv) > 2 else "france"
    n_q = int(sys.argv[3] if len(sys.argv) > 3 else 300)
    cfg = load_config("configs/default.yaml")
    k = int(sys.argv[4]) if len(sys.argv) > 4 else int(cfg.stage2.k_name)
    threads = int(cfg.stage2.threads)

    print(f"=== probe_prune {split}/{country} n={n_q} k={k} ===", flush=True)
    frame = country_frame(cfg, split, country)
    s1 = frame.filter(pl.col("source") == 1).head(n_q)
    pool = frame.filter(pl.col("source") != 1)
    print(f"s1={s1.height:,} pool={pool.height:,}\n", flush=True)

    for field, col in FIELDS:
        print(f"--- {field} ---", flush=True)
        print(f"{'max_df':>7} {'vocab':>8} {'nnz/row':>8} {'ms/query':>9} "
              f"{'overlap@k':>10} {'top1_same':>10} {'empty':>6}", flush=True)
        baseline_sets: list[set[int]] | None = None
        baseline_best: list[int | None] | None = None
        for max_df in GRID:
            kw = dict(analyzer=cfg.stage2.analyzer,
                      ngram_range=tuple(cfg.stage2.ngram_range), dtype=np.float32,
                      sublinear_tf=True, min_df=cfg.stage2.min_df)
            if max_df < 1.0:
                kw["max_df"] = max_df
            try:
                vec = TfidfVectorizer(**kw).fit(frame.get_column(col).to_list())
            except ValueError as exc:            # min_df and max_df crossed over
                print(f"{max_df:>7} {'--':>8} {'--':>8} {'--':>9} "
                      f"pruned to an empty vocabulary ({exc})", flush=True)
                continue

            def mat(rows: pl.DataFrame) -> sp.csr_matrix:
                m = normalize(vec.transform(rows.get_column(col).to_list())
                              .astype(np.float32, copy=False), norm="l2",
                              copy=False).tocsr()
                if field == "addr":
                    empty = (rows.get_column("addr_tier") == "empty").to_numpy()
                    if empty.any():
                        row_of = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
                        m.data[empty[row_of]] = 0
                        m.eliminate_zeros()
                return m

            pm = mat(pool)
            nnz = pm.nnz / max(pm.shape[0], 1)
            sets, best, seconds = _topk_sets(mat(s1), pool_matrix_t(pm), k, threads)
            del pm
            if baseline_sets is None:
                baseline_sets, baseline_best = sets, best
                ov, t1 = 1.0, 1.0
            else:
                ov = float(np.mean([len(a & b) / k for a, b in zip(sets, baseline_sets)]))
                t1 = float(np.mean([a == b for a, b in zip(best, baseline_best)]))
            empty = sum(1 for b in best if b is None)
            print(f"{max_df:>7} {len(vec.vocabulary_):>8,} {nnz:>8.1f} "
                  f"{seconds / max(s1.height, 1) * 1e3:>9.3f} {ov:>10.3f} {t1:>10.3f} "
                  f"{empty:>6}", flush=True)
        print(flush=True)

    print("overlap@k is measured against max_df=1.0, the config as committed. It is a\n"
          "retrieval-agreement proxy, not recall against ground truth: a pruned setting\n"
          "could in principle drop a distractor and raise true recall. Only the train val\n"
          "labels can settle that, which is what G2.1 does.", flush=True)


if __name__ == "__main__":
    main()
