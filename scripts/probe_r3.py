"""Does R3 (the combined name+address retriever) earn its 50% of forward cost?

R3 is 8.85 of the 17.53 ms/query forward budget -- half of Stage 2's projected runtime
sits in this one retriever. Dropping it would save ~17 h of the ~41 h projection. The
question is what that costs in recall, and unlike `max_df` this one can be answered with
REAL LABELS rather than a proxy: train val has ground truth, so this measures recall
against truth, not agreement with an unpruned ranking.

The specific hypothesis worth killing or confirming: R1 retrieves 50 by name, R2
retrieves 50 by address, and the merge caps at k_total=100. R3 scores the mean of the
two field cosines (hstack with sqrt(.5) weights), so a pair R3 ranks highly usually
ranks somewhere in R1 or R2 as well. If that is right, R3's marginal contribution after
the union is near zero and it is 17 h of duplicated work.

Measured per retriever and per union:
  recall_macro   mean over queries of |retrieved AND truth| / |truth|
  recall_micro   total true matches found / total true matches
  r3_unique      true matches R3 found that R1 and R2 both missed -- the whole question
  r3_uniq_top10  those unique finds ranked within keep_top_per_retriever, so the merge's
                 protection guarantees they survive the cap (the rest only might)

Two recall ceilings are reported alongside, because neither is R3's fault and confusing
them with it would overstate what any retriever can do:
  in-country     truth living in another country, which a per-country search cannot reach
  in-pool        truth whose record is missing from the pool entirely

Usage: python -m scripts.probe_r3 <split> <country> [n_queries] [k]
"""
from __future__ import annotations

import sys
import time

import numpy as np
import polars as pl
import scipy.sparse as sp

from src.config import load_config
from src.io_utils import current_rss_gb
from src.stage2_search import _matrix, country_frame, pool_matrix_t, topk_t
from src.stage2_vectorize import fit_country_vectorizers

SEED = 42


def _retrieve(vecs, field: str, k: int, queries: pl.DataFrame, pool: pl.DataFrame,
              pool_ids: pl.Series, threads: int) -> tuple[list[dict[str, int]], float]:
    """Top-k pool ids per query row, with each hit's rank. Production code paths only."""
    t = time.perf_counter()
    target = _matrix(vecs, field, pool.get_column("name_core").to_list(),
                     pool.get_column("address_norm").to_list(),
                     pool.get_column("addr_tier").to_list())
    target_t = pool_matrix_t(target)
    del target
    build = time.perf_counter() - t

    qm = _matrix(vecs, field, queries.get_column("name_core").to_list(),
                 queries.get_column("address_norm").to_list(),
                 queries.get_column("addr_tier").to_list())
    t = time.perf_counter()
    qi, pi, _cos = topk_t(qm, target_t, k, threads)
    seconds = time.perf_counter() - t
    del target_t, qm

    # topk_t returns hits ordered by descending similarity within each query, so a
    # running counter per query row is that retriever's rank (1-based, as the merge
    # expects).
    hits: list[dict[str, int]] = [dict() for _ in range(queries.height)]
    # Gather only the ids actually retrieved. Materialising all 4.1M pool ids as Python
    # strings costs ~400MB per call, three times over, on a machine that has been
    # OOM-killed on this project before.
    hit_ids = pool_ids.gather(pi).to_list()
    rank_of: dict[int, int] = {}
    for q, cid in zip(qi.tolist(), hit_ids):
        r = rank_of.get(q, 0) + 1
        rank_of[q] = r
        hits[q].setdefault(cid, r)
    print(f"    build={build:.1f}s search={seconds:.2f}s "
          f"-> {seconds / max(queries.height, 1) * 1e3:.2f} ms/query "
          f"rss={current_rss_gb():.2f}GB", flush=True)
    return hits, seconds / max(queries.height, 1) * 1e3


def main() -> None:
    split = sys.argv[1] if len(sys.argv) > 1 else "train"
    country = sys.argv[2] if len(sys.argv) > 2 else "india"
    n_q = int(sys.argv[3]) if len(sys.argv) > 3 else 1500
    cfg = load_config("configs/default.yaml")
    k = int(sys.argv[4]) if len(sys.argv) > 4 else int(cfg.stage2.k_name)
    threads = int(cfg.stage2.threads)
    keep_top = int(cfg.stage2.keep_top_per_retriever)

    print(f"=== probe_r3 {split}/{country} n={n_q} k={k} "
          f"threads={threads} keep_top={keep_top} ===", flush=True)

    frame = country_frame(cfg, split, country)
    pool = frame.filter(pl.col("source") != 1)
    pool_ids = pool.get_column("entity_id")
    s1 = frame.filter(pl.col("source") == 1)

    # Val only: the fit half is what a Phase B model would train on, and measuring recall
    # on it would be measuring the sample the vectorizers were fitted over.
    val = (pl.scan_parquet(f"{cfg.paths.artifacts}/{split}/split.parquet")
           .filter(pl.col("split") == "val").collect().get_column("entity_id"))
    queries = (s1.filter(pl.col("entity_id").is_in(val))
               .sort("entity_id"))
    if queries.height > n_q:
        queries = queries.sample(n=n_q, seed=SEED, shuffle=False).sort("entity_id")
    print(f"pool={pool.height:,}  val S1 in country={s1.filter(pl.col('entity_id').is_in(val)).height:,}"
          f"  sampled={queries.height:,}  rss={current_rss_gb():.2f}GB", flush=True)

    # Ground truth for exactly these queries.
    q_ids = queries.get_column("entity_id")
    gt = (pl.scan_parquet(f"{cfg.paths.artifacts}/{split}/gt_links.parquet")
          .filter(pl.col("s1_id").is_in(q_ids)).collect())
    in_pool = set(pool_ids.to_list())
    truth_all: dict[str, set[str]] = {}
    for s1_id, match_id in zip(gt.get_column("s1_id").to_list(),
                               gt.get_column("match_id").to_list()):
        truth_all.setdefault(s1_id, set()).add(match_id)
    # Reachability ceiling: a per-country search can only ever find truth in this
    # country's pool. Splitting this out keeps R3's contribution honest.
    truth: dict[str, set[str]] = {q: {m for m in ms if m in in_pool}
                                  for q, ms in truth_all.items()}
    n_truth_all = sum(len(v) for v in truth_all.values())
    n_truth = sum(len(v) for v in truth.values())
    print(f"truth links={n_truth_all:,}  reachable in this country's pool={n_truth:,} "
          f"({n_truth / max(n_truth_all, 1):.3f})", flush=True)
    print(f"  -> {n_truth_all - n_truth:,} links are unreachable by ANY per-country "
          f"retriever; that is a Stage 2 design ceiling, not R3's doing.\n", flush=True)

    fit_t = time.perf_counter()
    vecs = fit_country_vectorizers(frame.get_column("name_core").to_list(),
                                   frame.get_column("address_norm").to_list(), cfg)
    print(f"fit {time.perf_counter() - fit_t:.1f}s  rss={current_rss_gb():.2f}GB\n",
          flush=True)

    per_ms: dict[str, float] = {}
    hits: dict[str, list[dict[str, int]]] = {}
    for rid, field in (("R1", "name"), ("R2", "addr"), ("R3", "comb")):
        print(f"  {rid} ({field}, k={k}):", flush=True)
        hits[rid], per_ms[rid] = _retrieve(vecs, field, k, queries, pool, pool_ids,
                                           threads)

    qlist = q_ids.to_list()
    scored = [(q, truth[q]) for q in qlist if truth.get(q)]
    print(f"\nqueries with at least one reachable truth link: {len(scored):,}\n",
          flush=True)

    def report(label: str, sets: list[set[str]]) -> None:
        macro = float(np.mean([len(s & t) / len(t) for (_q, t), s in zip(scored, sets)]))
        found = sum(len(s & t) for (_q, t), s in zip(scored, sets))
        tot = sum(len(t) for _q, t in scored)
        print(f"{label:<16}{macro:>14.4f}{found / max(tot, 1):>14.4f}", flush=True)

    idx = {q: i for i, q in enumerate(qlist)}
    def keyset(rids: tuple[str, ...]) -> list[set[str]]:
        out = []
        for q, _t in scored:
            i = idx[q]
            s: set[str] = set()
            for rid in rids:
                s |= set(hits[rid][i].keys())
            out.append(s)
        return out

    print(f"{'retrieved by':<16}{'recall_macro':>14}{'recall_micro':>14}", flush=True)
    for rids in (("R1",), ("R2",), ("R3",), ("R1", "R2"), ("R1", "R2", "R3")):
        report("+".join(rids), keyset(rids))

    # The whole question: truth R3 found that neither R1 nor R2 did.
    uniq = uniq_top = 0
    affected = 0
    for q, t in scored:
        i = idx[q]
        r12 = set(hits["R1"][i]) | set(hits["R2"][i])
        only3 = (set(hits["R3"][i]) & t) - r12
        if only3:
            affected += 1
        uniq += len(only3)
        uniq_top += sum(1 for m in only3 if hits["R3"][i][m] <= keep_top)
    tot = sum(len(t) for _q, t in scored)
    print(f"\nR3-unique true matches: {uniq:,} of {tot:,} reachable links "
          f"({uniq / max(tot, 1):.4f})", flush=True)
    print(f"  ... of which rank <= keep_top ({keep_top}), so protected from the cap: "
          f"{uniq_top:,} ({uniq_top / max(tot, 1):.4f})", flush=True)
    print(f"  queries where R3 adds anything at all: {affected:,} of {len(scored):,} "
          f"({affected / max(len(scored), 1):.4f})", flush=True)

    fwd = per_ms["R1"] + per_ms["R2"] + per_ms["R3"]
    print(f"\nforward cost: R1 {per_ms['R1']:.2f} + R2 {per_ms['R2']:.2f} + "
          f"R3 {per_ms['R3']:.2f} = {fwd:.2f} ms/query", flush=True)
    print(f"R3 is {per_ms['R3'] / max(fwd, 1e-9):.1%} of forward cost and buys "
          f"{uniq / max(tot, 1):+.4f} recall_micro.", flush=True)
    print("\nThis is recall against ground truth, not a proxy. It is measured on one "
          "country of one split,\nso it bounds the decision for that country only; the "
          "cost side (the % above) is what generalises.", flush=True)


if __name__ == "__main__":
    main()
