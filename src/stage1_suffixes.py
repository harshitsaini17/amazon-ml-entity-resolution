"""Learned droppable affixes, per country (H4).

Nothing here knows the name of a single country or legal form. Affixes are counted per
country group and judged by evidence, so a country absent from train (France) is handled
by the same code as one present in it, and so is the empty country "".

Two rules, because only train has labels:
  - labeled:   an affix is droppable when true pairs often carry it on one side only.
  - unlabeled: fall back to shape — short tokens attached to many different names.
"""
from __future__ import annotations

import polars as pl

POSITIONS = ("tail", "head")


_AFFIX_FRAME_SCHEMA = {
    "country": pl.String, "affix": pl.String, "head_remainder": pl.String,
    "position": pl.String, "n_tokens": pl.UInt8,
}


def _affix_frame(names: pl.DataFrame, position: str, n: int) -> pl.DataFrame:
    """Every name's affix of `n` tokens at `position`, with the remainder it leaves.

    Names with `n` tokens or fewer are excluded, matching `strip_affixes`, which requires
    `len(tokens) > n`. Without that guard a two-token name would be counted as its own
    tail bigram — an affix stripping can never remove — inflating counts relative to what
    actually happens and letting a whole name look droppable.

    The empty case is returned explicitly rather than computed: when no name is longer
    than `n` tokens, the dynamic-length slice below produces a null-dtype column and
    `list.join` rejects it. Real data reaches this for any country whose names are all
    short, so it is a correctness guard, not test scaffolding.
    """
    base = names.filter(
        (pl.col("name_norm").str.len_chars() > 0)
        & (pl.col("name_norm").str.split(" ").list.len() > n)
    )
    if base.height == 0:
        return pl.DataFrame(schema=_AFFIX_FRAME_SCHEMA)

    toks = pl.col("name_norm").str.split(" ")
    if position == "tail":
        affix = toks.list.tail(n)
        remainder = toks.list.slice(0, toks.list.len() - n)
    else:
        affix = toks.list.head(n)
        remainder = toks.list.slice(n)

    return (
        base.select(
            pl.col("country"),
            affix.list.join(" ").alias("affix"),
            remainder.list.join(" ").alias("head_remainder"),
        )
        .filter(pl.col("affix").str.len_chars() > 0)
        .with_columns(
            pl.lit(position).alias("position"),
            pl.lit(n, dtype=pl.UInt8).alias("n_tokens"),
        )
    )


def candidate_affixes(names: pl.DataFrame, cfg) -> pl.DataFrame:
    """Frequent tail (1-3 token) and head (1-2 token) n-grams per country.

    `names` needs `country` (already normalized) and `name_norm`. Grouping is on the
    country column as it stands: no filtering, no enumeration, no mapping, so "" and an
    unseen country are ordinary groups.
    """
    s = cfg.stage1.suffix
    limits = {"tail": s.max_tail_tokens, "head": s.max_head_tokens}

    parts = [
        _affix_frame(names, position, n)
        for position in POSITIONS
        for n in range(1, limits[position] + 1)
    ]
    if not parts:
        return pl.DataFrame(schema=_CANDIDATE_SCHEMA)

    per_country = (
        names.filter(pl.col("name_norm").str.len_chars() > 0)
        .group_by("country")
        .agg(pl.len().alias("n_names_in_country"))
    )

    grouped = (
        pl.concat(parts)
        .group_by("country", "affix", "position", "n_tokens")
        .agg(
            pl.len().alias("count"),
            pl.col("head_remainder").n_unique().alias("n_distinct_heads"),
        )
        .join(per_country, on="country", how="left")
    )

    # A candidate must clear both an absolute floor and a share of its own country, so a
    # small country cannot have every one of its names' endings promoted to an affix.
    threshold = pl.max_horizontal(
        pl.lit(s.min_count, dtype=pl.Float64),
        pl.col("n_names_in_country") * s.min_share,
    )
    return (
        grouped.filter(pl.col("count") >= threshold)
        .drop("n_names_in_country")
        .sort("country", "position", "n_tokens", "count", "affix",
               descending=[False, False, False, True, False])
    )


_CANDIDATE_SCHEMA = {
    "country": pl.String, "affix": pl.String, "position": pl.String,
    "n_tokens": pl.UInt8, "count": pl.UInt32, "n_distinct_heads": pl.UInt32,
}


_SIDE_SCHEMA = {"pair_id": pl.UInt32, "country": pl.String, "affix": pl.String}


def _side_affixes(pairs: pl.DataFrame, name_col: str, position: str, n: int) -> pl.DataFrame:
    """One side's affix per pair. Empty frame returned explicitly for the same
    null-dtype reason as `_affix_frame`."""
    indexed = pairs.with_row_index("pair_id").filter(
        pl.col(name_col).str.split(" ").list.len() > n
    )
    if indexed.height == 0:
        return pl.DataFrame(schema=_SIDE_SCHEMA)

    toks = pl.col(name_col).str.split(" ")
    affix = toks.list.tail(n) if position == "tail" else toks.list.head(n)
    return (
        indexed.select(
            pl.col("pair_id"),
            pl.col("country"),
            affix.list.join(" ").alias("affix"),
        )
        .filter(pl.col("affix").str.len_chars() > 0)
    )


def score_droppability_labeled(cands: pl.DataFrame, pairs: pl.DataFrame, cfg) -> pl.DataFrame:
    """`droppability` = of the true pairs carrying this affix at all, the share that
    carry it on one side only. Droppable at or above `cfg.stage1.suffix.droppability_min`.

    The denominator is pairs where the affix appears on at least one side, not every pair
    in the country: the question is "when this affix shows up, how often is it optional?"
    Dividing by all of a country's pairs would only re-measure how common the affix is.

    `pairs` needs `country`, `s1_name`, `m_name`, all normalized the same way as `cands`.
    """
    keys = ["country", "affix", "position", "n_tokens"]
    if cands.is_empty():
        return cands.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("droppability"),
            pl.lit(False, dtype=pl.Boolean).alias("droppable"),
        )

    stats = []
    for position in POSITIONS:
        sizes = cands.filter(pl.col("position") == position)["n_tokens"].unique().to_list()
        for n in sorted(int(x) for x in sizes):
            left = _side_affixes(pairs, "s1_name", position, n)
            right = _side_affixes(pairs, "m_name", position, n)
            # Full outer join keeps a pair when either side carries the affix; the inner
            # join counts the pairs where both do.
            either = (
                left.join(right, on=["pair_id", "country", "affix"], how="full", coalesce=True)
                .group_by("country", "affix").agg(pl.len().alias("n_either"))
            )
            both = (
                left.join(right, on=["pair_id", "country", "affix"], how="inner")
                .group_by("country", "affix").agg(pl.len().alias("n_both"))
            )
            stats.append(
                either.join(both, on=["country", "affix"], how="left")
                .with_columns(
                    pl.col("n_both").fill_null(0),
                    pl.lit(position).alias("position"),
                    pl.lit(n, dtype=pl.UInt8).alias("n_tokens"),
                )
            )

    measured = pl.concat(stats)
    return (
        cands.join(measured.select(keys + ["n_either", "n_both"]), on=keys, how="left")
        .with_columns(pl.col("n_either").fill_null(0), pl.col("n_both").fill_null(0))
        .with_columns(
            pl.when(pl.col("n_either") > 0)
            .then((pl.col("n_either") - pl.col("n_both")) / pl.col("n_either"))
            .otherwise(None)
            .alias("droppability")
        )
        .with_columns(
            (pl.col("droppability") >= cfg.stage1.suffix.droppability_min)
            .fill_null(False).alias("droppable")
        )
        .drop("n_either", "n_both")
    )


def score_droppability_unlabeled(cands: pl.DataFrame, cfg) -> pl.DataFrame:
    """Shape-based fallback for a country with no labels (France in test).

    Short tokens attached to many different names look like a legal form; a long word is
    more likely part of the business name ("restaurant"), and dropping that would destroy
    the signal the name carries. Deliberately conservative: a missed legal form costs a
    little recall, a wrongly dropped word costs precision, which counts double.
    """
    s = cfg.stage1.suffix
    max_token_len = (
        pl.col("affix").str.split(" ").list.eval(pl.element().str.len_chars()).list.max()
    )
    return cands.with_columns(
        pl.lit(None, dtype=pl.Float64).alias("droppability"),
        (
            (max_token_len <= s.unlabeled_max_chars_per_token)
            & (pl.col("n_distinct_heads") >= s.unlabeled_min_distinct_heads)
        ).alias("droppable"),
    )


def score_droppability(cands: pl.DataFrame, pairs: pl.DataFrame | None, cfg) -> pl.DataFrame:
    """Route each country to the rule its evidence supports.

    A country with true pairs is judged by them; one without (France, or "" if it never
    appears in train) falls back to shape. Split by which countries actually have pairs
    rather than by name, so no country is ever special-cased.
    """
    if pairs is None or pairs.is_empty():
        return score_droppability_unlabeled(cands, cfg).with_columns(
            pl.lit("unlabeled").alias("rule")
        )

    labeled_countries = set(pairs["country"].unique().to_list())
    has_labels = pl.col("country").is_in(labeled_countries)

    labeled = score_droppability_labeled(
        cands.filter(has_labels), pairs, cfg
    ).with_columns(pl.lit("labeled").alias("rule"))
    unlabeled = score_droppability_unlabeled(
        cands.filter(~has_labels), cfg
    ).with_columns(pl.lit("unlabeled").alias("rule"))

    return pl.concat([labeled, unlabeled], how="diagonal").sort(
        "country", "position", "n_tokens", "count", "affix",
        descending=[False, False, False, True, False],
    )


def droppable_sets(affixes: pl.DataFrame) -> dict[str, dict[str, frozenset[str]]]:
    """{country: {"tail": frozenset, "head": frozenset}} for `strip_affixes`."""
    out: dict[str, dict[str, frozenset[str]]] = {}
    keep = affixes.filter(pl.col("droppable"))
    for (country, position), part in keep.group_by(["country", "position"]):
        out.setdefault(country, {}).setdefault(position, frozenset())
        out[country][position] = frozenset(part["affix"].to_list())
    for country in out:
        out[country].setdefault("tail", frozenset())
        out[country].setdefault("head", frozenset())
    return out
