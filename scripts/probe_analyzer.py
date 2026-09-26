"""Which representation should a field use? Cost and recall, measured per field.

G2.5 established that retrieval cost is driven by how many pool records share a term
with the query, so a denser representation is a slower one. Address was measured first
(`reports/calib/analyzer_*.log`) and moved from `char_wb` 3-grams to word tokens for a
~5x drop in nnz/row at roughly neutral recall.

That fix relocated the bottleneck rather than removing it: on train/us the address
retriever now costs 20.4 ms/query and NAME costs 98.9, so name is ~83% of forward cost
while still using the `char_wb` 3-grams that proved pathological for address. This script
therefore takes the field as an argument, so the same measurement can settle name.

Reported per analyzer, for the GRID field only; the other field is held at its committed
setting so the union isolates one change:
  nnz/row    pool matrix density -- the cost driver
  ms/query   at the config's production thread count
  r_field    recall_micro of this field's retriever alone
  r_union    recall_micro of this field plus the other field at committed settings
  empty      query rows whose vector is all zero, so they retrieve nothing

Usage: python -m scripts.probe_analyzer <split> <country> [name|addr] [n_queries] [k]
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

# The text column and whether an `empty` address tier must be forced to a zero row.
COLUMN = {"name": "name_core", "addr": "address_norm"}
ZERO_EMPTY = {"name": False, "addr": True}

# (label, TfidfVectorizer overrides). Same grid for both fields; the committed row is
# labelled at runtime by comparing against the config rather than hard-coded here.
GRID: tuple[tuple[str, dict], ...] = (
    ("char_wb 3", dict(analyzer="char_wb", ngram_range=(3, 3))),
    ("char_wb 4", dict(analyzer="char_wb", ngram_range=(4, 4))),
    ("char_wb 5", dict(analyzer="char_wb", ngram_range=(5, 5))),
    ("word 1",    dict(analyzer="word", ngram_range=(1, 1))),
    ("word 1-2",  dict(analyzer="word", ngram_range=(1, 2))),
)


def committed(cfg, field: str) -> dict:
    """What configs/default.yaml currently uses for this field."""
    if field == "name":
        return dict(analyzer=cfg.stage2.analyzer, ngram_range=tuple(cfg.stage2.ngram_range))
    return dict(analyzer=cfg.stage2.addr_analyzer,
                ngram_range=tuple(cfg.stage2.addr_ngram_range))


def _fit(texts: list[str], cfg, **over) -> TfidfVectorizer:
    kw = dict(dtype=np.float32, sublinear_tf=True, min_df=cfg.stage2.min_df)
    kw.update(over)
    return TfidfVectorizer(**kw).fit(texts)


def _mat(vec: TfidfVectorizer, rows: pl.DataFrame, field: str) -> sp.csr_matrix:
    m = normalize(vec.transform(rows.get_column(COLUMN[field]).to_list())
                  .astype(np.float32, copy=False), norm="l2", copy=False).tocsr()
    if ZERO_EMPTY[field]:
        # An `empty` address tier contributes a zero row, not the vector of the empty
        # string -- the same rule transform_addr_masked applies in production.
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
    # Gather only retrieved ids: materialising all pool ids as Python strings costs
    # hundreds of MB, and this loop runs once per analyzer.
    for q, cid in zip(qi.tolist(), pool_ids.gather(pi).to_list()):
        out[q].add(cid)
    return out, seconds / max(n_rows, 1) * 1e3


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    country = sys.argv[2] if len(sys.argv) > 2 else "india"
    field = sys.argv[3] if len(sys.argv) > 3 else "addr"
    if field not in COLUMN:
        raise SystemExit(f"field must be one of {sorted(COLUMN)}, got {field!r}")
    other = "addr" if field == "name" else "name"
    n_q = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    cfg = load_config("configs/default.yaml")
    k = int(sys.argv[5]) if len(sys.argv) > 5 else int(cfg.stage2.k_addr)
    threads = int(cfg.stage2.threads)

    print(f"=== probe_analyzer {split}/{country} field={field} n={n_q} k={k} "
          f"threads={threads} ===", flush=True)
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

    # The other field once, at committed settings, so the union isolates this field.
    t = time.perf_counter()
    ov = _fit(frame.get_column(COLUMN[other]).to_list(), cfg, **committed(cfg, other))
    o_pool_t = pool_matrix_t(_mat(ov, pool, other))
    base_hits, base_ms = _retrieve(_mat(ov, queries, other), o_pool_t, k,
                                   threads, pool_ids, queries.height)
    del o_pool_t
    r_base = sum(len(base_hits[i] & tr) for i, tr in scored) / max(n_links, 1)
    c = committed(cfg, other)
    print(f"{other} baseline ({c['analyzer']} {c['ngram_range']}): {base_ms:.2f} ms/query  "
          f"recall_micro={r_base:.4f}  ({time.perf_counter() - t:.0f}s)\n", flush=True)

    texts = frame.get_column(COLUMN[field]).to_list()
    mine = committed(cfg, field)
    print(f"{'analyzer':<22}{'vocab':>10}{'nnz/row':>9}{'ms/query':>10}"
          f"{'r_' + field:>9}{'r_union':>9}{'empty':>7}", flush=True)
    for label, over in GRID:
        if over["analyzer"] == mine["analyzer"] and over["ngram_range"] == mine["ngram_range"]:
            label = f"{label} (committed)"
        try:
            fv = _fit(texts, cfg, **over)
        except ValueError as exc:
            print(f"{label:<22} empty vocabulary ({exc})", flush=True)
            continue
        pm = _mat(fv, pool, field)
        nnz = pm.nnz / max(pm.shape[0], 1)
        pool_t = pool_matrix_t(pm)
        del pm
        qm = _mat(fv, queries, field)
        empty = int((np.diff(qm.indptr) == 0).sum())
        hits, ms = _retrieve(qm, pool_t, k, threads, pool_ids, queries.height)
        del pool_t, qm
        r_field = sum(len(hits[i] & tr) for i, tr in scored) / max(n_links, 1)
        r_union = sum(len(((hits[i] | base_hits[i]) & tr)) for i, tr in scored) / max(n_links, 1)
        print(f"{label:<22}{len(fv.vocabulary_):>10,}{nnz:>9.1f}{ms:>10.2f}"
              f"{r_field:>9.4f}{r_union:>9.4f}{empty:>7}", flush=True)

    print("\nRecall is against ground truth on one country of one split. `empty` matters:\n"
          "a word analyzer can leave a short text with no in-vocabulary token at all,\n"
          "which retrieves nothing and is invisible in a cost table.", flush=True)


if __name__ == "__main__":
    main()
