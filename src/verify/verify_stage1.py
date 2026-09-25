"""Stage 1 gates G1.1-G1.4 (spec section 8).

G1.4 is the load-bearing one: every Stage 2 retriever searches within a country, so if
true pairs disagree about country the whole Stage 2 design is invalid. G1.3 is the one that
can embarrass normalization — it asks whether normalizing actually helped, measured as the
AUC separating true pairs from hard negatives, and a normalization that destroys signal
shows up here as a drop against the raw baseline.

Polars rather than DuckDB here (Stage 0 used SQL): the work is token joins and string
similarity over `norm.parquet`, which is what Polars is already doing in Stage 1, and
rapidfuzz has to be called from Python either way.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz.fuzz import token_set_ratio

from src.io_utils import read_json, read_parquet_metadata, write_gates

# Scored field pairs: (metric name, s1-side column, candidate-side column, gated?).
# `name_core` is reported but not gated: the spec gates name and address only, and coring is
# judged by Stage 2 recall rather than by separability on its own.
SCORED_FIELDS = (
    ("name_raw", "name_raw", True),
    ("name_norm", "name_norm", True),
    ("address_raw", "address_raw", True),
    ("address_norm", "address_norm", True),
    ("name_core", "name_core", False),
)


def roc_auc(pos: list[float], neg: list[float]) -> float:
    """AUC via the rank-sum identity, ties counted as half.

    No sklearn: the identity is three lines and this avoids a dependency for one number.
    An empty side raises rather than returning 0.5 — an AUC over no positives is undefined,
    and returning a number would let G1.3 compare two meaningless values and report PASS.
    """
    if not len(pos) or not len(neg):
        raise ValueError(
            f"roc_auc needs at least one positive and one negative; got "
            f"{len(pos)} positive and {len(neg)} negative"
        )
    scores = np.concatenate([np.asarray(pos, dtype=np.float64),
                             np.asarray(neg, dtype=np.float64)])
    order = np.argsort(scores, kind="stable")
    ranks = np.empty(scores.shape[0], dtype=np.float64)
    ranks[order] = np.arange(1, scores.shape[0] + 1, dtype=np.float64)

    # Average the ranks inside each tie group, which is what makes a tie worth half.
    sorted_scores = scores[order]
    start = 0
    for i in range(1, sorted_scores.shape[0] + 1):
        if i == sorted_scores.shape[0] or sorted_scores[i] != sorted_scores[start]:
            if i - start > 1:
                ranks[order[start:i]] = ranks[order[start:i]].mean()
            start = i

    n_pos, n_neg = len(pos), len(neg)
    rank_sum = ranks[:n_pos].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def _token_rows(lf: pl.LazyFrame, id_col: str, name_col: str = "name_norm") -> pl.LazyFrame:
    """(id, country, token), one row per token. Empty names contribute nothing."""
    return (
        lf.filter(pl.col(name_col).str.len_chars() > 0)
        .select(
            pl.col(id_col),
            pl.col("country"),
            pl.col(name_col).str.split(" ").alias("_tok"),
        )
        # Explicit rather than defaulted: Polars 2.0 flips `empty_as_null`, and a silent
        # change in what an empty token list explodes to would change which records qualify
        # as hard negatives. The filter below drops both "" and null, so the two settings
        # agree here — pinning it keeps that true.
        .explode("_tok", empty_as_null=True)
        .filter(pl.col("_tok").str.len_chars() > 0)
        .rename({"_tok": "token"})
    )


def build_hard_negatives(norm: pl.LazyFrame, links: pl.LazyFrame, queries: pl.LazyFrame,
                         cfg, n: int | None = None) -> pl.LazyFrame:
    """For each query S1 entity, up to `n` pool records in the same country that share a
    `name_norm` token with it and are not true matches.

    These are the negatives G1.3 scores against. They have to be hard: random pool records
    would be separable by almost anything, and the gate would pass on a normalization that
    destroyed real signal.

    Deterministic without sampling state: candidates are ordered by a seeded hash of the
    candidate id, and the first `n` are taken. Re-running gives the same set, which the
    spec's determinism rule requires of the gate too, not only of the stages.

    Bounded per (country, token) by `max_pool_per_token`, because a common token would
    otherwise dominate: "ltd" alone matches on the order of a million India pool names, and
    the token join would materialise tens of millions of rows for the sake of five
    negatives per entity. The cap keeps the candidates a deterministic subset of the
    qualifying set rather than all of it, which is recorded in the metrics.
    """
    n = n or cfg.verify.stage1.n_hard_negatives
    seed = cfg.seed
    cap = cfg.verify.stage1.max_pool_per_token

    q_tokens = _token_rows(queries, "entity_id")
    pool = norm.filter(pl.col("source") != 1).select(
        pl.col("entity_id").alias("cand_id"), "country", "name_norm"
    )
    p_tokens = (
        _token_rows(pool, "cand_id")
        # Only tokens some query actually has: everything downstream then runs over a small
        # slice of the pool instead of all of it.
        .join(q_tokens.select("country", "token").unique(), on=["country", "token"], how="semi")
        .with_columns(pl.col("cand_id").hash(seed=seed).alias("_h"))
        .sort("_h")
        .group_by("country", "token")
        .head(cap)
    )

    return (
        q_tokens.join(p_tokens, on=["country", "token"], how="inner")
        .select("entity_id", "cand_id", "_h")
        .unique(subset=["entity_id", "cand_id"])
        # A true match is not a negative. Anti-join on the pair, not on cand_id alone: a
        # record that matches one entity is a perfectly good negative for another.
        .join(
            links.select(pl.col("s1_id").alias("entity_id"), pl.col("match_id").alias("cand_id")),
            on=["entity_id", "cand_id"], how="anti",
        )
        .sort("entity_id", "_h", "cand_id")
        .group_by("entity_id", maintain_order=True)
        .head(n)
        .drop("_h")
    )


def empty_core_share(norm: pl.LazyFrame, affixes: pl.DataFrame) -> tuple[float, int]:
    """G1.2: share of names where stripping *would* empty `name_core`.

    `strip_affixes` never actually empties a core — it falls back to the full name — so the
    measurable quantity is names whose entire text is a droppable affix. Those are exactly
    the names the fallback saves, and the gate asks how often it has to.

    Position is ignored: a whole name matching a droppable head or a droppable tail would be
    emptied either way.
    """
    droppable = (
        affixes.filter(pl.col("droppable"))
        .select("country", pl.col("affix").alias("name_norm"))
        .unique()
    )
    named = norm.filter(pl.col("name_norm").str.len_chars() > 0)
    total = named.select(pl.len()).collect().item()
    if total == 0:
        return 0.0, 0
    hits = (
        named.select("country", "name_norm")
        .join(droppable.lazy(), on=["country", "name_norm"], how="semi")
        .select(pl.len())
        .collect()
        .item()
    )
    return hits / total, int(hits)


def same_country_share(norm: pl.LazyFrame, links: pl.LazyFrame) -> tuple[float, int, int]:
    """G1.4: (share, total pairs, differing pairs) for normalized country equality.

    An inner join on both sides, so a pair is only counted when both records were found;
    Stage 0 already proved every match id exists (G0.5), so a shortfall here would mean
    Stage 1 dropped a record, which G1.1 would also catch.
    """
    left = norm.select(pl.col("entity_id").alias("s1_id"), pl.col("country").alias("c1"))
    right = norm.select(pl.col("entity_id").alias("match_id"), pl.col("country").alias("c2"))
    joined = links.join(left, on="s1_id", how="inner").join(right, on="match_id", how="inner")
    got = joined.select(
        pl.len().alias("total"),
        (pl.col("c1") != pl.col("c2")).sum().alias("differing"),
    ).collect()
    total = int(got["total"].item())
    differing = int(got["differing"].item())
    if total == 0:
        return 0.0, 0, 0
    return (total - differing) / total, total, differing


def _raw_fields(cfg, split: str) -> pl.LazyFrame:
    """entity_id, name_raw, address_raw across all three sources. G1.3 needs the raw text to
    have a baseline to compare normalization against."""
    adir = Path(cfg.paths.artifacts) / split
    return pl.concat([
        pl.scan_parquet(adir / f"raw_s{s}.parquet").select(
            "entity_id", "name_raw", "address_raw"
        )
        for s in (1, 2, 3)
    ])


def _score_pairs(pairs: pl.DataFrame) -> dict[str, list[float]]:
    """token_set_ratio per scored field, over already-materialised pairs.

    Nulls become "": rapidfuzz rejects None, and an absent address is a real state in this
    data (344,883 empty addresses on the train split), so it has to score rather than raise.
    """
    out: dict[str, list[float]] = {}
    for metric, col, _gated in SCORED_FIELDS:
        left = pairs[f"l_{col}"].fill_null("").to_list()
        right = pairs[f"r_{col}"].fill_null("").to_list()
        out[metric] = [token_set_ratio(a, b) for a, b in zip(left, right)]
    return out


def _auc_inputs(cfg, split: str, mode: str) -> tuple[pl.DataFrame, pl.DataFrame, dict]:
    """(positive pairs, negative pairs, info) with both raw and normalized fields attached.

    Restricted to a deterministic sample of `val` entities: G1.3 needs a few thousand pairs
    to estimate an AUC, and scoring all 7.6M true pairs through a Python string metric would
    cost hours for no extra confidence. Sampled by a seeded hash of the entity id rather
    than by taking a prefix, because ids are sorted and a prefix is one region of the id
    space.
    """
    adir = Path(cfg.paths.artifacts) / split
    n_entities = cfg.verify.stage1.n_auc_entities
    norm = pl.scan_parquet(adir / "norm.parquet")
    links = pl.scan_parquet(adir / "gt_links.parquet").select("s1_id", "match_id")

    val_ids = (
        pl.scan_parquet(adir / "split.parquet")
        .filter(pl.col("split") == "val")
        .select("entity_id")
    )
    sampled = (
        val_ids.with_columns(pl.col("entity_id").hash(seed=cfg.seed).alias("_h"))
        .sort("_h")
        .head(n_entities)
        .select("entity_id")
    )

    queries = norm.join(sampled, on="entity_id", how="semi").select(
        "entity_id", "country", "name_norm"
    )
    pos_pairs = links.join(
        sampled.select(pl.col("entity_id").alias("s1_id")), on="s1_id", how="semi"
    ).select(pl.col("s1_id").alias("entity_id"), pl.col("match_id").alias("cand_id"))
    neg_pairs = build_hard_negatives(norm, links, queries, cfg)

    fields = norm.select("entity_id", "name_norm", "name_core", "address_norm").join(
        _raw_fields(cfg, split), on="entity_id", how="left"
    )
    cols = ["name_raw", "name_norm", "name_core", "address_raw", "address_norm"]

    def attach(pairs: pl.LazyFrame) -> pl.DataFrame:
        left = fields.select(
            pl.col("entity_id"), *[pl.col(c).alias(f"l_{c}") for c in cols]
        )
        right = fields.select(
            pl.col("entity_id").alias("cand_id"), *[pl.col(c).alias(f"r_{c}") for c in cols]
        )
        return (
            pairs.join(left, on="entity_id", how="inner")
            .join(right, on="cand_id", how="inner")
            .sort("entity_id", "cand_id")
            .collect()
        )

    pos, neg = attach(pos_pairs), attach(neg_pairs)
    info = {
        "val_entities_sampled": int(sampled.select(pl.len()).collect().item()),
        "positive_pairs": pos.height,
        "negative_pairs": neg.height,
        "negatives_per_entity_cap": cfg.verify.stage1.n_hard_negatives,
        "pool_per_token_cap": cfg.verify.stage1.max_pool_per_token,
    }
    return pos, neg, info


def _check_mode(cfg, split: str, mode: str) -> None:
    """Refuse to verify artifacts built in a different mode.

    Dev mode subsamples, so verifying full-mode files while reading dev-mode run metrics
    would mix row counts from one run with distributions from another and report gate
    results for a combination that never existed. Checked up front, before any gate is
    evaluated, because the alternative found in practice was a FileNotFoundError thrown
    after every gate had been computed and then discarded unwritten.
    """
    path = Path(cfg.paths.artifacts) / split / "norm.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} is missing; run `--stage 1 --split {split} --mode {mode}` first"
        )
    stored = read_parquet_metadata(path).get("mode")
    if stored != mode:
        raise ValueError(
            f"{path} was written in mode {stored!r} but --verify 1 --mode {mode} was "
            f"requested. Re-run `--stage 1 --split {split} --mode {mode}` first, or verify "
            f"mode {stored!r}: gate results that mix modes describe no actual run."
        )
    metrics_path = Path(cfg.paths.reports) / f"stage1_run_{split}_{mode}.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"{metrics_path} is missing, so the report-only metrics for split {split!r} in "
            f"mode {mode!r} cannot be read; re-run that stage to regenerate it"
        )


def verify(cfg, mode: str) -> tuple[dict, bool]:
    gates: list[dict] = []
    metrics: dict = {"stage": 1, "mode": mode, "config_hash": cfg.hash}

    for split in ("train", "test"):
        _check_mode(cfg, split, mode)

    for split in ("train", "test"):
        adir = Path(cfg.paths.artifacts) / split
        norm = pl.scan_parquet(adir / "norm.parquet")
        affixes = pl.read_parquet(adir / "affixes.parquet")
        sm: dict = {}

        # G1.1, per source: rows in = rows out. Per source and not just in total, so a row
        # lost from one source and gained in another cannot cancel out.
        out_by_source = (
            norm.group_by("source").agg(pl.len().alias("rows_out")).sort("source").collect()
        )
        counts = dict(zip(out_by_source["source"].to_list(), out_by_source["rows_out"].to_list()))
        sm["rows_by_source"] = {}
        for source in (1, 2, 3):
            rows_in = (
                pl.scan_parquet(adir / f"raw_s{source}.parquet").select(pl.len()).collect().item()
            )
            rows_out = int(counts.get(source, 0))
            sm["rows_by_source"][f"source{source}"] = {"rows_in": rows_in, "rows_out": rows_out}
            gates.append({
                "gate": f"G1.1 {split}/source{source}",
                "threshold": "rows out = rows in (exact)",
                "measured": f"in={rows_in:,} out={rows_out:,} (diff {rows_out - rows_in:+d})",
                "status": "PASS" if rows_out == rows_in else "FAIL",
            })

        # G1.2: how often the never-empty-core fallback has to save a name.
        share, hits = empty_core_share(norm, affixes)
        sm["empty_core"] = {"share": share, "names": hits}
        limit = cfg.gates.g1_2_max_empty_core_share
        gates.append({
            "gate": f"G1.2 {split}",
            "threshold": f"below {limit:.3%}",
            "measured": f"{share:.4%} ({hits:,} names)",
            "status": "PASS" if share < limit else "FAIL",
        })

        # G1.3 and G1.4 need labels. Test has none, and inventing them is exactly what the
        # spec forbids, so both are measured on train and reported as not applicable here.
        links_path = adir / "gt_links.parquet"
        if not links_path.exists():
            sm["labels"] = "absent: G1.3 and G1.4 are measured on train only"
            metrics[split] = sm
            continue

        links = pl.scan_parquet(links_path).select("s1_id", "match_id")
        c_share, c_total, c_diff = same_country_share(norm, links)
        sm["same_country"] = {"share": c_share, "pairs": c_total, "differing": c_diff}
        floor = cfg.gates.g1_4_min_same_country_share
        gates.append({
            "gate": f"G1.4 {split}",
            "threshold": f"at least {floor:.1%} of true pairs share a country",
            "measured": f"{c_share:.4%} ({c_diff:,} of {c_total:,} differ)",
            "status": "PASS" if c_share >= floor else "FAIL",
        })

        pos, neg, info = _auc_inputs(cfg, split, mode)
        sm["auc_inputs"] = info
        pos_scores = _score_pairs(pos)
        neg_scores = _score_pairs(neg)
        aucs = {
            metric: roc_auc(pos_scores[metric], neg_scores[metric])
            for metric, _col, _gated in SCORED_FIELDS
        }
        sm["auc"] = aucs
        tol = cfg.gates.g1_3_auc_tolerance
        for field in ("name", "address"):
            raw_auc, norm_auc = aucs[f"{field}_raw"], aucs[f"{field}_norm"]
            gates.append({
                "gate": f"G1.3 {split}/{field}",
                "threshold": f"normalized AUC >= raw AUC - {tol}",
                "measured": f"raw={raw_auc:.4f} norm={norm_auc:.4f} "
                            f"(delta {norm_auc - raw_auc:+.4f})",
                "status": "PASS" if norm_auc >= raw_auc - tol else "FAIL",
            })

        # Report-only: how often normalization makes a true pair exactly equal. This is what
        # normalization is for, and it is not a gate because a low number is informative
        # rather than wrong.
        equal = (
            links.join(
                norm.select(pl.col("entity_id").alias("s1_id"),
                            pl.col("name_norm").alias("n1"),
                            pl.col("address_norm").alias("a1")),
                on="s1_id", how="inner")
            .join(
                norm.select(pl.col("entity_id").alias("match_id"),
                            pl.col("name_norm").alias("n2"),
                            pl.col("address_norm").alias("a2")),
                on="match_id", how="inner")
            .select(
                pl.len().alias("pairs"),
                (pl.col("n1") == pl.col("n2")).mean().alias("name_equal"),
                (pl.col("a1") == pl.col("a2")).mean().alias("address_equal"),
                ((pl.col("n1") == pl.col("n2")) & (pl.col("a1") == pl.col("a2")))
                .mean().alias("both_equal"),
            )
            .collect()
            .to_dicts()[0]
        )
        sm["normalized_equality"] = equal
        metrics[split] = sm

    # Affix tables per country, for the report (spec section 8, report-only).
    affix_summary = {}
    for split in ("train", "test"):
        affixes = pl.read_parquet(Path(cfg.paths.artifacts) / split / "affixes.parquet")
        affix_summary[split] = {
            "candidates": affixes.height,
            "droppable": int(affixes["droppable"].sum()),
            "by_country": (
                affixes.group_by("country")
                .agg(pl.len().alias("candidates"), pl.col("droppable").sum().alias("droppable"))
                .sort("country")
                .to_dicts()
            ),
        }
    metrics["affixes"] = affix_summary

    for split in ("train", "test"):
        run_metrics = read_json(f"{cfg.paths.reports}/stage1_run_{split}_{mode}.json")
        metrics[split]["tier_distribution"] = run_metrics["addr_tier"]
        metrics[split]["strip_cap_residual"] = run_metrics["strip_cap_residual"]

    ok = write_gates(gates, f"{cfg.paths.reports}/stage1_gates_{mode}.md")
    if not ok:
        Path(cfg.paths.reports, "BLOCKERS.md").write_text(
            "# Blockers\n\n## Stage 1\n\nOne or more of gates G1.1-G1.4 failed. See "
            f"`reports/stage1_gates_{mode}.md` for the measured values. Per the spec's gate "
            "discipline, later stages must not run until these are resolved.\n\nG1.4 in "
            "particular is load-bearing: every Stage 2 retriever searches within a country, "
            "so if true pairs disagree about country, country cannot be a hard filter and "
            "the Stage 2 design has to change.\n"
        )
    return metrics, ok
