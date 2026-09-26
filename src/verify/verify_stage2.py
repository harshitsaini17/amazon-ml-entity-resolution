"""Stage 2 gates. Candidate recall is the ceiling on everything downstream.

Recall is measured over the entities Stage 2 actually SEARCHED, not over all of val.
`query_cap_per_country` reduces queries and never the pool, so every searched query
still competes against its country's whole pool: recall per searched query is an
unbiased estimate of full-scale recall. What the cap costs is coverage, which is
reported separately (`coverage_*`) and never folded into the recall number -- mixing
them would hide a retrieval regression behind a cap change, or vice versa.

Scope note: the plan's section-9 diagnostic suite (per-retriever recall curves, missed
-pair cosine distributions, tie mass, drift tables) is not implemented. The gates below
are what decide whether the pipeline may proceed; the diagnostics informed Phase B
feature design, which is out of Phase A scope.
"""
from __future__ import annotations

from pathlib import Path

import polars as pl

from src.io_utils import read_parquet_metadata, write_gates
from src.stage2_merge import candidates_dir
from src.stage2_search import query_ids

# G2.2 bands. Below the FAIL line the pipeline stops rather than tuning thresholds
# against a candidate set that cannot reach a good score.
def _cands(cfg, split: str) -> pl.LazyFrame:
    return pl.scan_parquet(candidates_dir(cfg, split) / "**/*.parquet")


def _truth_links(cfg, split: str, s1_ids: pl.Series) -> pl.LazyFrame:
    """True (s1_id, match_id) pairs for the given entities."""
    return (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "gt_links.parquet")
            .filter(pl.col("s1_id").is_in(s1_ids.implode()))
            .select("s1_id", pl.col("match_id").alias("cand_id")))


def pair_recall(candidates: pl.DataFrame | pl.LazyFrame,
                gt_links: pl.DataFrame | pl.LazyFrame,
                val_ids: list[str]) -> float:
    """Share of true links present in the candidate set.

    A left join, never a Python loop: train val carries millions of links. An entity
    with no candidate row contributes misses rather than vanishing, which is why the
    join is from truth to candidates and not the other way round.
    """
    truth = (gt_links.lazy().filter(pl.col("s1_id").is_in(pl.Series(val_ids).implode()))
             .select("s1_id", pl.col("match_id").alias("cand_id")))
    cands = candidates.lazy().select("s1_id", "cand_id").unique()
    joined = truth.join(cands.with_columns(pl.lit(True).alias("_hit")),
                        on=["s1_id", "cand_id"], how="left")
    agg = joined.select(pl.len().alias("n"),
                        pl.col("_hit").fill_null(False).sum().alias("hit")).collect()
    n = int(agg.item(0, "n"))
    return float(agg.item(0, "hit")) / n if n else 0.0


def entity_recall(candidates: pl.DataFrame | pl.LazyFrame,
                  gt_links: pl.DataFrame | pl.LazyFrame,
                  val_ids: list[str]) -> dict:
    """Per-entity buckets. `none_retrieved` is the share guaranteed to score 0."""
    truth = (gt_links.lazy().filter(pl.col("s1_id").is_in(pl.Series(val_ids).implode()))
             .select("s1_id", pl.col("match_id").alias("cand_id")))
    cands = candidates.lazy().select("s1_id", "cand_id").unique()
    per = (truth.join(cands.with_columns(pl.lit(True).alias("_hit")),
                      on=["s1_id", "cand_id"], how="left")
           .group_by("s1_id")
           .agg(pl.len().alias("n"), pl.col("_hit").fill_null(False).sum().alias("hit"))
           .collect())
    n_ent = per.height
    if not n_ent:
        return {"all_retrieved": 0.0, "some_retrieved": 0.0, "none_retrieved": 0.0,
                "n_entities_with_truth": 0}
    allr = int((per.get_column("hit") == per.get_column("n")).sum())
    some = int((per.get_column("hit") > 0).sum())
    return {"all_retrieved": allr / n_ent,
            "some_retrieved": some / n_ent,
            "none_retrieved": (n_ent - some) / n_ent,
            "n_entities_with_truth": n_ent}


def recall_at_k(candidates: pl.DataFrame | pl.LazyFrame,
                gt_links: pl.DataFrame | pl.LazyFrame,
                val_ids: list[str], k: int) -> float:
    """Recall using only candidates at `final_rank` <= k, from stored ranks.

    No re-search: the ranks Stage 2 wrote are what a smaller K_total would have kept.
    """
    return pair_recall(candidates.lazy().filter(pl.col("final_rank") <= k),
                       gt_links, val_ids)


def verify(cfg, mode: str) -> tuple[dict, bool]:
    split = "train"
    adir = Path(cfg.paths.artifacts) / split
    cands = _cands(cfg, split)

    searched = query_ids(cfg, split, mode).get_column("entity_id")
    val = (pl.scan_parquet(adir / "split.parquet").filter(pl.col("split") == "val")
           .collect().get_column("entity_id"))
    # Recall is judged over searched entities only; see the module docstring.
    searched_val = searched.filter(searched.is_in(val.implode()))
    ids = searched_val.to_list()

    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash,
                     "n_searched": searched.len(), "n_searched_val": len(ids),
                     "n_val_total": val.len()}
    if mode == "dev":
        metrics["mode_note"] = "dev subsamples the pool, so recall here is optimistic"

    # --- coverage, reported next to recall but never mixed into it
    n_s1 = (pl.scan_parquet(adir / "norm.parquet").filter(pl.col("source") == 1)
            .select(pl.len()).collect().item())
    metrics["coverage_searched_share"] = searched.len() / n_s1 if n_s1 else 0.0
    metrics["n_s1_total"] = n_s1

    # --- G2.2 recall
    gt = pl.scan_parquet(adir / "gt_links.parquet")
    r_pair = pair_recall(cands, gt, ids)
    metrics["pair_recall"] = r_pair
    metrics["entity_recall"] = entity_recall(cands, gt, ids)
    metrics["recall_curve"] = {str(k): recall_at_k(cands, gt, ids, k)
                              for k in (10, 25, 50, 100, 150)}

    rows: list[dict] = []
    if r_pair >= cfg.gates.g2_2_recall_pass:
        status = "PASS"
    elif r_pair >= cfg.gates.g2_2_recall_warn:
        status = "WARN"
    else:
        status = "FAIL"
    note = ""
    if r_pair >= 0.9999:
        # A perfect number is likelier to be leakage than retrieval: a val S1 present in
        # its own pool retrieves itself and every gate looks excellent.
        note = " (recall 1.000 -- check for val S1 leaking into the pool)"
    rows.append({"gate": f"G2.2 {split}/val recall",
                 "threshold": f"PASS >= {cfg.gates.g2_2_recall_pass}, "
                              f"WARN >= {cfg.gates.g2_2_recall_warn}",
                 "measured": f"{r_pair:.4f} over {len(ids):,} searched val entities{note}",
                 "status": status})

    # --- G2.1 structural integrity
    struct = cands.select(
        pl.len().alias("n_rows"),
        pl.col("s1_id").n_unique().alias("n_s1"),
        (pl.struct("s1_id", "cand_id").n_unique()).alias("n_unique_pairs"),
        (pl.col("cand_id").str.starts_with("S2-")
         | pl.col("cand_id").str.starts_with("S3-")).all().alias("ids_well_formed"),
    ).collect()
    dupes = int(struct.item(0, "n_rows") - struct.item(0, "n_unique_pairs"))
    # Candidate country must equal the query's country: a cross-country pair means the
    # per-country pools were built wrong and G1.4's 100% would be meaningless.
    norm = (pl.scan_parquet(adir / "norm.parquet").select("entity_id", "country"))
    cross = (cands.select("s1_id", "cand_id", "country")
             .join(norm.rename({"entity_id": "cand_id", "country": "_cand_country"}),
                   on="cand_id", how="left")
             .filter(pl.col("_cand_country") != pl.col("country"))
             .select(pl.len()).collect().item())
    missing_rows = len(ids) - int(
        cands.filter(pl.col("s1_id").is_in(pl.Series(ids).implode()))
        .select(pl.col("s1_id").n_unique()).collect().item())
    ok_struct = dupes == 0 and cross == 0 and bool(struct.item(0, "ids_well_formed"))
    rows.append({"gate": "G2.1 integrity",
                 "threshold": "0 duplicate pairs, 0 cross-country, ids well formed",
                 "measured": f"dupes={dupes} cross_country={cross} "
                             f"ids_ok={bool(struct.item(0, 'ids_well_formed'))} "
                             f"(searched val entities with no candidate row: {missing_rows:,})",
                 "status": "PASS" if ok_struct else "FAIL"})

    # --- G2.3 caps
    per_s1 = (cands.group_by("s1_id").agg(pl.len().alias("n"))
              .select(pl.col("n").mean().alias("mean"),
                      pl.col("n").max().alias("max")).collect())
    mean_n, max_n = float(per_s1.item(0, "mean")), int(per_s1.item(0, "max"))
    hard = int(cfg.stage2.hard_cap)
    rows.append({"gate": "G2.3 candidates per S1",
                 "threshold": f"mean <= {cfg.stage2.k_total}, max <= hard_cap {hard}",
                 "measured": f"mean={mean_n:.1f} max={max_n}",
                 "status": "PASS" if mean_n <= cfg.stage2.k_total and max_n <= hard else "FAIL"})
    metrics["candidates_per_s1"] = {"mean": mean_n, "max": max_n}
    metrics["n_candidate_rows"] = int(struct.item(0, "n_rows"))

    # --- G2.4 train/test provenance: only meaningful once test has run
    test_dir = candidates_dir(cfg, "test")
    test_parts = sorted(test_dir.rglob("*.parquet")) if test_dir.exists() else []
    if test_parts:
        train_parts = sorted(candidates_dir(cfg, split).rglob("*.parquet"))
        m_train = read_parquet_metadata(train_parts[0])
        m_test = read_parquet_metadata(test_parts[0])
        # search_hash ignores the query cap (coverage, not candidate generation). Files
        # merged before it existed fall back to the full candidate hash.
        key = ("search_hash" if "search_hash" in m_train and "search_hash" in m_test
               else "config_hash")
        h_train, h_test = m_train.get(key), m_test.get(key)
        rows.append({"gate": "G2.4 same config both splits",
                     "threshold": "train hash == test hash",
                     "measured": f"{key}: train={h_train} test={h_test}",
                     "status": "PASS" if h_train == h_test else "FAIL"})
    else:
        # WARN, not PASS: the gate is genuinely unresolved until test candidates exist,
        # and write_gates only accepts PASS/WARN/FAIL so an invented status would throw.
        rows.append({"gate": "G2.4 same config both splits", "threshold": "train == test",
                     "measured": "test candidates not built yet (re-run after test)",
                     "status": "WARN"})

    ok = write_gates(rows, f"reports/stage2_gates_{mode}.md")
    metrics["gates"] = rows
    return metrics, ok
