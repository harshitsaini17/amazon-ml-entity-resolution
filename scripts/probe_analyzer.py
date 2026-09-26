"""Can a cheaper address representation cut the near-quadratic cost without the recall?

G2.5 established that address retrieval is the entire runtime problem: it scales as
pool^1.79 (28.7 ms/q at france's 1.4M pool, 190.2 ms/q at india's 4.1M) while name scales
sublinearly. It also established that address carries the recall: 0.817 alone against
name's 0.394. So the expensive retriever and the valuable one are the same, and trimming
it blindly is what `max_df` already proved costly.

The mechanism is density. `char_wb` 3-grams on addresses produce fragments (" ro", "oad",
" st") shared by a large fraction of a country's records, and cost is driven by how many
pool records share an n-gram with the query. Longer n-grams and word tokens are both more
selective per term. The question is whether selectivity costs recall, and train val has
ground-truth labels, so this is measured against truth rather than an agreement proxy.

Reported per analyzer, all for the ADDRESS field only:
  nnz/row    pool matrix density -- the cost driver
  ms/query   at the config's production thread count
  r_addr     recall_micro of address retrieval alone
  r_union    recall_micro of name (unchanged baseline) + this address
  empty      query rows whose address vector is all zero, so they retrieve nothing

Name is vectorised once with the committed settings and reused, so `r_union` isolates the
address change.

Usage: python -m scripts.probe_analyzer <split> <country> [n_queries] [k]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from src.config import load_config
from src.io_utils import current_rss_gb
from src.stage2_search import country_frame, pool_matrix_t, topk_t

SEED = 42

# (label, TfidfVectorizer overrides). The baseline replicates configs/default.yaml.
GRID: tuple[tuple[str, dict], ...] = (
    ("char_wb 3 (committed)", dict(analyzer="char_wb", ngram_range=(3, 3))),
    ("char_wb 4",             dict(analyzer="char_wb", ngram_range=(4, 4))),
    ("char_wb 5",             dict(analyzer="char_wb", ngram_range=(5, 5))),
    ("word 1",                dict(analyzer="word", ngram_range=(1, 1))),
    ("word 1-2",              dict(analyzer="word", ngram_range=(1, 2))),
)


def _fit(texts: list[str], cfg, **over) -> TfidfVectorizer:
    kw = dict(dtype=np.float32, sublinear_tf=True, min_df=cfg.stage2.min_df)
    kw.update(over)
    return TfidfVectorizer(**kw).fit(texts)


def _mat(vec: TfidfVectorizer, rows: pl.DataFrame, col: str,
         zero_empty: bool) -> sp.csr_matrix:
    m = normalize(vec.transform(rows.get_column(col).to_list())
                  .astype(np.float32, copy=False), norm="l2", copy=False).tocsr()
    if zero_empty:
        # An `empty` address tier must contribute a zero row, not the vector of the
        # empty string -- the same rule transform_addr_masked applies in production.
        mask = (rows.get_column("addr_tier") == "empty").to_numpy()
        if mask.any():
            row_of = np.repeat(np.arange(m.shape[0]), np.diff(m.indptr))
            m.data[mask[row_of]] = 0
            m.eliminate_zeros()
    return m


def _retrieve(qm: sp.csr_matrix, pool_t: sp.csr_matrix, k: int, threads: int,
              pool_ids: pl.Series, n_rows: int) -> tuple[list[set[str]], float]:
    t = time.perf_counter()
    qi, pi, _cos = topk_t(qm, pool_t, k, threads)
    seconds = time.perf_counter() - t
    out: list[set[str]] = [set() for _ in range(n_rows)]
    # Gather only retrieved ids: materialising all 4.1M pool ids as Python strings costs
    # ~400MB, and this loop runs once per analyzer.
    for q, cid in zip(qi.tolist(), pool_ids.gather(pi).to_list()):
        out[q].add(cid)
    return out, seconds / max(n_rows, 1) * 1e3


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    country = sys.argv[2] if len(sys.argv) > 2 else "india"
    n_q = int(sys.argv[3]) if len(sys.argv) > 3 else 600
    cfg = load_config("configs/default.yaml")
    k = int(sys.argv[4]) if len(sys.argv) > 4 else int(cfg.stage2.k_addr)
    threads = int(cfg.stage2.threads)

    print(f"=== probe_analyzer {split}/{country} n={n_q} k={k} threads={threads} ===",
          flush=True)
    frame = country_frame(cfg, split, country)
    pool = frame.filter(pl.col("source") != 1)
    pool_ids = pool.get_column("entity_id")
    s1 = frame.filter(pl.col("source") == 1)

    val = (pl.scan_parquet(f"{cfg.paths.artifacts}/{split}/split.parquet")
           .filter(pl.col("split") == "val").collect().get_column("entity_id"))
    queries = s1.filter(pl.col("entity_id").is_in(val.implode())).sort("entity_id")
    if queries.height > n_q:
        queries = queries.sample(n=n_q, seed=SEED, shuffle=False).sort("entity_id")
    q_ids = queries.get_column("entity_id")
    print(f"pool={pool.height:,} queries={queries.height:,} "
          f"rss={current_rss_gb():.2f}GB", flush=True)

    gt = (pl.scan_parquet(f"{cfg.paths.artifacts}/{split}/gt_links.parquet")
          .filter(pl.col("s1_id").is_in(q_ids.implode())).collect())
    in_pool = set(pool_ids.to_list())
    truth: dict[str, set[str]] = {}
    for a, b in zip(gt.get_column("s1_id").to_list(), gt.get_column("match_id").to_list()):
        if b in in_pool:
            truth.setdefault(a, set()).add(b)
    qlist = q_ids.to_list()
    scored = [(i, truth[q]) for i, q in enumerate(qlist) if truth.get(q)]
    n_links = sum(len(t) for _i, t in scored)
    print(f"queries with reachable truth: {len(scored):,}  links: {n_links:,}\n",
          flush=True)

    # Name once, with the committed settings, so the union isolates the address change.
    t = time.perf_counter()
    nv = _fit(frame.get_column("name_core").to_list(), cfg,
              analyzer=cfg.stage2.analyzer, ngram_range=tuple(cfg.stage2.ngram_range))
    n_pool_t = pool_matrix_t(_mat(nv, pool, "name_core", False))
    name_hits, name_ms = _retrieve(_mat(nv, queries, "name_core", False), n_pool_t, k,
                                   threads, pool_ids, queries.height)
    del n_pool_t
    r_name = sum(len(name_hits[i] & t) for i, t in scored) / max(n_links, 1)
    print(f"name baseline: {name_ms:.2f} ms/query  recall_micro={r_name:.4f}  "
          f"({time.perf_counter() - t:.0f}s)\n", flush=True)

    addrs = frame.get_column("address_norm").to_list()
    print(f"{'analyzer':<22}{'vocab':>10}{'nnz/row':>9}{'ms/query':>10}"
          f"{'r_addr':>9}{'r_union':>9}{'empty':>7}", flush=True)
    for label, over in GRID:
        try:
            av = _fit(addrs, cfg, **over)
        except ValueError as exc:
            print(f"{label:<22} empty vocabulary ({exc})", flush=True)
            continue
        pm = _mat(av, pool, "address_norm", True)
        nnz = pm.nnz / max(pm.shape[0], 1)
        pool_t = pool_matrix_t(pm)
        del pm
        qm = _mat(av, queries, "address_norm", True)
        empty = int((np.diff(qm.indptr) == 0).sum())
        hits, ms = _retrieve(qm, pool_t, k, threads, pool_ids, queries.height)
        del pool_t, qm
        r_addr = sum(len(hits[i] & t) for i, t in scored) / max(n_links, 1)
        r_union = sum(len(((hits[i] | name_hits[i]) & t)) for i, t in scored) / max(n_links, 1)
        print(f"{label:<22}{len(av.vocabulary_):>10,}{nnz:>9.1f}{ms:>10.2f}"
              f"{r_addr:>9.4f}{r_union:>9.4f}{empty:>7}", flush=True)

    print("\nRecall is against ground truth on one country of one split. `empty` matters:\n"
          "a word analyzer can leave a short address with no in-vocabulary token at all,\n"
          "which retrieves nothing and is invisible in a cost table.", flush=True)


if __name__ == "__main__":
    main()
