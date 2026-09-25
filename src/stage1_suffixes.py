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


def _n_tokens(col: str = "name_norm") -> pl.Expr:
    """Token count without splitting into a list, so nothing is allocated per row.

    Counts runs of non-space rather than separators. `normalize_text` already collapses
    whitespace, so on real data the two agree, but counting runs is the true token count
    for any input: a stray double space would make a separator count claim one token too
    many, admit a name whose whole text is its own affix, and let that name look
    droppable."""
    return pl.col(col).str.count_matches(r"\S+")


def _affix_patterns(position: str, n: int) -> tuple[str, str]:
    """(extract, remove) patterns for the `n`-token affix at `position`.

    Static patterns over the string rather than `list.tail`/`list.slice`, for two reasons.
    A dynamic-length slice resolves to Null dtype when a batch comes out empty, and
    `list.join` then rejects it — which the streaming engine can hit on any batch, not just
    an empty input. And the list form allocates five exploded frames per pass, which does
    not fit in the memory this machine has. `{n}` repetition is supported by the Rust
    engine; look-around is not, and none is needed here.
    """
    rep = "" if n == 1 else rf"(?:\s\S+){{{n - 1}}}"
    if position == "tail":
        return rf"(\S+{rep})$", rf"\s\S+{rep}$"
    return rf"^(\S+{rep})", rf"^\S+{rep}\s"


def _affix_frame(names, position: str, n: int) -> pl.LazyFrame:
    """Every name's affix of `n` tokens at `position`, with the remainder it leaves.

    Lazy in and out: the caller collects only the final per-country aggregate, so the
    per-row intermediate never has to fit in memory.

    Names with `n` tokens or fewer are excluded, matching `strip_affixes`, which requires
    `len(tokens) > n`. Without that guard a two-token name would be counted as its own
    tail bigram — an affix stripping can never remove — inflating counts relative to what
    actually happens and letting a whole name look droppable.
    """
    extract, remove = _affix_patterns(position, n)
    return (
        names.lazy()
        .filter((pl.col("name_norm").str.len_chars() > 0) & (_n_tokens() > n))
        .select(
            pl.col("country"),
            pl.col("name_norm").str.extract(extract, 1).alias("affix"),
            pl.col("name_norm").str.replace(remove, "").alias("head_remainder"),
        )
        .filter(pl.col("affix").is_not_null() & (pl.col("affix").str.len_chars() > 0))
        .with_columns(
            pl.lit(position).alias("position"),
            pl.lit(n, dtype=pl.UInt8).alias("n_tokens"),
        )
    )


def _head_diversity(lf: pl.LazyFrame, counted: pl.DataFrame, limits: dict,
                    countries: list[str] | None) -> pl.DataFrame:
    """Distinct remainders per candidate affix, for the countries that need the number.

    Computed in its own pass, over candidates only, because it is the one aggregation here
    that cannot be done with a counter: `n_unique` must retain every distinct remainder
    string for every group it is still accumulating. Over 12.5M names and five affix sizes
    that is most of the dataset held as strings, and it is what the OOM killer took the
    first full run down on (anon-rss 5.9 GB against ~4 GB available).

    `countries` limits it to those with no labels, because only the unlabeled shape rule
    reads the result. Passing None computes it everywhere, which is what small inputs and
    the tests do.
    """
    if countries is not None and not countries:
        return pl.DataFrame(schema={
            "country": pl.String, "affix": pl.String, "position": pl.String,
            "n_tokens": pl.UInt8, "n_distinct_heads": pl.UInt32,
        })

    parts = []
    for position in POSITIONS:
        for n in range(1, limits[position] + 1):
            wanted = counted.filter(
                (pl.col("position") == position) & (pl.col("n_tokens") == n)
            ).select("country", "affix")
            if countries is not None:
                wanted = wanted.filter(pl.col("country").is_in(countries))
            if wanted.height == 0:
                continue
            parts.append(
                _affix_frame(lf, position, n)
                # Semi-join first: everything below then runs over candidate affixes only,
                # not over every name in the split.
                .join(wanted.lazy(), on=["country", "affix"], how="semi")
                .select("country", "affix", "head_remainder")
                .unique()
                .group_by("country", "affix")
                .agg(pl.len().alias("n_distinct_heads"))
                .with_columns(
                    pl.lit(position).alias("position"),
                    pl.lit(n, dtype=pl.UInt8).alias("n_tokens"),
                )
            )
    if not parts:
        return pl.DataFrame(schema={
            "country": pl.String, "affix": pl.String, "position": pl.String,
            "n_tokens": pl.UInt8, "n_distinct_heads": pl.UInt32,
        })
    return pl.concat(parts).collect(engine="streaming").cast(
        {"n_distinct_heads": pl.UInt32}
    )


def candidate_affixes(names, cfg, labeled_countries: list[str] | None = None) -> pl.DataFrame:
    """Frequent tail (1-3 token) and head (1-2 token) n-grams per country.

    `names` is a DataFrame or LazyFrame with `country` (already normalized) and
    `name_norm`. Grouping is on the country column as it stands: no filtering, no
    enumeration, no mapping, so "" and an unseen country are ordinary groups.

    Two stages, for memory. Counting comes first, one affix size at a time, each collected
    on its own: the state is one counter per distinct affix, and the result is bounded by
    the affixes clearing the thresholds (thousands) rather than by the number of records.
    Head diversity is then a second pass over those candidates only — see `_head_diversity`
    for why it cannot share the first pass.

    `labeled_countries` is optional and only narrows the second pass. Countries in it keep
    `n_distinct_heads` null, meaning "not measured", which is honest: the labeled rule that
    judges them never reads it.
    """
    s = cfg.stage1.suffix
    limits = {"tail": s.max_tail_tokens, "head": s.max_head_tokens}
    lf = names.lazy()

    counts = []
    for position in POSITIONS:
        for n in range(1, limits[position] + 1):
            counts.append(
                _affix_frame(lf, position, n)
                .group_by("country", "affix", "position", "n_tokens")
                .agg(pl.len().alias("count"))
                .collect(engine="streaming")
            )
    if not counts:
        return pl.DataFrame(schema=_CANDIDATE_SCHEMA)

    per_country = (
        lf.filter(pl.col("name_norm").str.len_chars() > 0)
        .group_by("country")
        .agg(pl.len().alias("n_names_in_country"))
        .collect(engine="streaming")
    )

    # A candidate must clear both an absolute floor and a share of its own country, so a
    # small country cannot have every one of its names' endings promoted to an affix.
    threshold = pl.max_horizontal(
        pl.lit(s.min_count, dtype=pl.Float64),
        pl.col("n_names_in_country") * s.min_share,
    )
    counted = (
        pl.concat(counts)
        .join(per_country, on="country", how="left")
        .filter(pl.col("count") >= threshold)
        .drop("n_names_in_country")
    )

    unmeasured = None
    if labeled_countries is not None:
        known = set(labeled_countries)
        unmeasured = sorted(
            c for c in counted["country"].unique().to_list() if c not in known
        )
    heads = _head_diversity(lf, counted, limits, unmeasured)

    return (
        counted.join(heads, on=["country", "affix", "position", "n_tokens"], how="left")
        .with_columns(pl.col("count").cast(pl.UInt32))
        .sort("country", "position", "n_tokens", "count", "affix",
              descending=[False, False, False, True, False])
    )


_CANDIDATE_SCHEMA = {
    "country": pl.String, "affix": pl.String, "position": pl.String,
    "n_tokens": pl.UInt8, "count": pl.UInt32,
    # Nullable: null means head diversity was not measured, because the country has labels
    # and the labeled rule does not read it.
    "n_distinct_heads": pl.UInt32,
}


def _side_affixes(pairs, name_col: str, position: str, n: int) -> pl.LazyFrame:
    """One side's affix per pair, lazy for the same memory reason as `_affix_frame`.
    `pair_id` is assigned before filtering so the two sides stay aligned."""
    extract, _ = _affix_patterns(position, n)
    return (
        pairs.lazy()
        .with_row_index("pair_id")
        .filter(_n_tokens(name_col) > n)
        .select(
            pl.col("pair_id"),
            pl.col("country"),
            pl.col(name_col).str.extract(extract, 1).alias("affix"),
        )
        .filter(pl.col("affix").is_not_null() & (pl.col("affix").str.len_chars() > 0))
    )


def score_droppability_labeled(cands: pl.DataFrame, pairs: pl.DataFrame, cfg) -> pl.DataFrame:
    """`droppability` = of the true pairs carrying this affix at all, the share that
    carry it on one side only. Droppable at or above `cfg.stage1.suffix.droppability_min`.

    The denominator is pairs where the affix appears on at least one side, not every pair
    in the country: the question is "when this affix shows up, how often is it optional?"
    Dividing by all of a country's pairs would only re-measure how common the affix is.

    That denominator (`n_pairs`) must also clear `droppability_min_pairs`, or the ratio is
    not evidence. Measured: "engineering" and "traders" each appeared in 2 true pairs,
    scored 1.0 and 0.5 on that basis, and were stripped as legal forms — "uniform
    engineering pvt ltd" lost its core down to "uniform" — while "pvt ltd", with 376 pairs,
    scored a real 0.62. An affix below the floor is left in place rather than sent to the
    shape rule: that rule is for countries with no labels at all, and guessing from shape
    where evidence merely happens to be thin would strip the same short descriptors.

    `pairs` needs `country`, `s1_name`, `m_name`, all normalized the same way as `cands`.
    """
    keys = ["country", "affix", "position", "n_tokens"]
    cands = cands.lazy().collect() if isinstance(cands, pl.LazyFrame) else cands
    if cands.is_empty():
        return cands.with_columns(
            pl.lit(None, dtype=pl.Float64).alias("droppability"),
            pl.lit(0, dtype=pl.UInt32).alias("n_pairs"),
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

    measured = pl.concat(stats).collect(engine="streaming")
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
            (
                (pl.col("droppability") >= cfg.stage1.suffix.droppability_min)
                & (pl.col("n_either") >= cfg.stage1.suffix.droppability_min_pairs)
            ).fill_null(False).alias("droppable")
        )
        # `n_pairs` is kept: it is the evidence behind every decision here, and the report
        # lists droppability per affix, which is not readable without its denominator.
        .rename({"n_either": "n_pairs"})
        .with_columns(pl.col("n_pairs").cast(pl.UInt32))
        .drop("n_both")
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
        # No labels, so no pair evidence exists; carried so both rules share a schema.
        pl.lit(0, dtype=pl.UInt32).alias("n_pairs"),
        (
            (max_token_len <= s.unlabeled_max_chars_per_token)
            # `fill_null(0)`: a null means head diversity was not measured for this
            # country, which happens only when it has labels and the labeled rule is what
            # judges it. Treating null as 0 keeps an unmeasured affix out of the droppable
            # set instead of letting a comparison against null decide it.
            & (pl.col("n_distinct_heads").fill_null(0) >= s.unlabeled_min_distinct_heads)
        ).alias("droppable"),
    )


def labeled_countries_in(pairs) -> list[str]:
    """The countries that have true pairs. One small query; never collects `pairs`."""
    if pairs is None:
        return []
    return sorted(
        pairs.lazy().select(pl.col("country").unique()).collect()["country"].to_list()
    )


def score_droppability(cands: pl.DataFrame, pairs: pl.DataFrame | None, cfg,
                       labeled_countries: list[str] | None = None) -> pl.DataFrame:
    """Route each country to the rule its evidence supports.

    A country with true pairs is judged by them; one without (France, or "" if it never
    appears in train) falls back to shape. Split by which countries actually have pairs
    rather than by name, so no country is ever special-cased.

    `labeled_countries` must be the same set `candidate_affixes` was given, and the caller
    passes one value to both rather than letting each compute its own. The two must agree:
    a country counted as labeled there has `n_distinct_heads` null (not measured), so if it
    were routed to the shape rule here, every one of its affixes would read as
    non-droppable and no legal form in that country would ever be stripped — a silent
    recall loss that no gate would attribute to this.
    """
    # Lazy-safe: `pairs` is 7.6M rows in the real run, so neither the emptiness check nor
    # the country list may collect it. Both queries return one small result.
    if pairs is None:
        empty = True
    else:
        empty = pairs.lazy().select(pl.len()).collect().item() == 0
    if empty:
        return score_droppability_unlabeled(cands, cfg).with_columns(
            pl.lit("unlabeled").alias("rule")
        )

    known = set(
        labeled_countries if labeled_countries is not None
        else labeled_countries_in(pairs)
    )
    has_labels = pl.col("country").is_in(known)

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


def _droppable_side(affixes: pl.DataFrame, position: str, n: int) -> pl.DataFrame:
    """The droppable affixes for one (position, n), as a join key table.

    Unique on (country, affix): a duplicate row would duplicate the record it joins
    against, silently inflating the output row count past the G1.1 rows-in = rows-out gate.
    """
    return (
        affixes.filter(
            pl.col("droppable")
            & (pl.col("position") == position)
            & (pl.col("n_tokens") == n)
        )
        .select("country", pl.col("affix").alias("_cand"))
        .unique(subset=["country", "_cand"], keep="first")
        .with_columns(pl.lit(True).alias("_hit"))
    )


def _strip_pass(lf: pl.LazyFrame, affixes: pl.DataFrame, position: str, n: int,
                only_when: pl.Expr | None = None) -> pl.LazyFrame:
    """One (position, n) stripping pass over `name_core`, accumulating `_legal_{position}`.

    Set membership is a left join on (country, affix) rather than `is_in` with a literal
    list, because the droppable set differs per country and there is no country
    enumeration anywhere in this pipeline. Both regexes are static per `n`; Polars rejects
    a per-row pattern ("dynamic pattern length in 'str.replace' expressions is not
    supported yet"), which is what rules out joining the pattern itself onto each row.
    """
    extract, remove = _affix_patterns(position, n)
    legal = f"_legal_{position}"

    eligible = _n_tokens("name_core") > n
    if only_when is not None:
        eligible = eligible & only_when

    lf = lf.with_columns(
        pl.when(eligible)
        .then(pl.col("name_core").str.extract(extract, 1))
        .otherwise(None)
        .alias("_cand")
    )
    side = _droppable_side(affixes, position, n)
    if side.height == 0:
        # Nothing droppable here: skip the join rather than paying for it per pass.
        # `_stripped` must still be cleared. Leaving it stale would let a tail strip from an
        # earlier pass satisfy `_head_done` and skip head stripping altogether, and this
        # path fires whenever a (position, n) has no droppable affix, which is common.
        return lf.with_columns(pl.lit(False).alias("_stripped")).drop("_cand")

    lf = lf.join(side.lazy(), on=["country", "_cand"], how="left")
    hit = pl.col("_hit").fill_null(False) & pl.col("_cand").is_not_null()

    # Stripped tokens accumulate in original order. Tails are removed outermost-first, so
    # each new one sits to the left of what came before and is prepended; a head is
    # removed once and prepended to the whole. This mirrors `strip_affixes`, whose
    # `removed = tokens[-n:] + removed` does the same, so `name_legal` reads as it did in
    # the name.
    joined = pl.when(pl.col(legal).str.len_chars() > 0).then(
        pl.col("_cand") + pl.lit(" ") + pl.col(legal)
    ).otherwise(pl.col("_cand"))

    return lf.with_columns(
        pl.when(hit).then(pl.col("name_core").str.replace(remove, ""))
          .otherwise(pl.col("name_core")).alias("name_core"),
        pl.when(hit).then(joined).otherwise(pl.col(legal)).alias(legal),
        hit.alias("_stripped"),
    ).drop("_cand", "_hit")


def strip_affixes_frame(lf: pl.LazyFrame, affixes: pl.DataFrame, cfg) -> pl.LazyFrame:
    """Vectorized `strip_affixes`: adds `name_core` and `name_legal` to a lazy frame.

    Same rule as the scalar version, which stays the reference implementation and is what
    `test_strip_frame.py` compares this against on random inputs. Tails are stripped
    repeatedly, longest n-gram first; heads once. A core is never emptied, because every
    removal pattern requires a space next to the affix and so always leaves a token
    standing — the scalar function's explicit fallback, obtained here from the pattern.

    Rounds are capped by `cfg.stage1.suffix.max_strip_rounds` instead of looping until
    nothing changes: each round adds joins to the query plan, and an unbounded loop over a
    lazy plan cannot test its own stop condition without collecting. The caller reports how
    many records still had a droppable tail when the cap was reached, so the cap is a
    measured choice rather than an assumption.
    """
    s = cfg.stage1.suffix
    lf = lf.with_columns(
        pl.col("name_norm").alias("name_core"),
        pl.lit("").alias("_legal_tail"),
        pl.lit("").alias("_legal_head"),
        pl.lit(False).alias("_stripped"),
    )

    # One strip per round, longest n-gram first, then restart at the longest. This is the
    # scalar loop's `break`, and it is not cosmetic: without it a round falls through to a
    # shorter n-gram and strips a different affix. "groupe de pvt ltd and co" loses "and co"
    # and then "ltd" at n=1, leaving core "pvt", where restarting strips "pvt ltd" at n=2
    # and leaves "groupe de" — a different core and a different `name_legal`.
    for _ in range(s.max_strip_rounds):
        lf = lf.with_columns(pl.lit(False).alias("_round_done"))
        for n in range(s.max_tail_tokens, 0, -1):
            lf = _strip_pass(lf, affixes, "tail", n, only_when=~pl.col("_round_done"))
            lf = lf.with_columns(
                (pl.col("_round_done") | pl.col("_stripped")).alias("_round_done")
            )

    # Heads once: `_head_done` keeps the shorter n from firing after the longer one has,
    # matching the scalar loop's `break`.
    lf = lf.with_columns(pl.lit(False).alias("_head_done"))
    for n in range(s.max_head_tokens, 0, -1):
        lf = _strip_pass(lf, affixes, "head", n, only_when=~pl.col("_head_done"))
        lf = lf.with_columns(
            (pl.col("_head_done") | pl.col("_stripped")).alias("_head_done")
        )

    joined = pl.when(
        (pl.col("_legal_head").str.len_chars() > 0) & (pl.col("_legal_tail").str.len_chars() > 0)
    ).then(pl.col("_legal_head") + pl.lit(" ") + pl.col("_legal_tail")).otherwise(
        pl.col("_legal_head") + pl.col("_legal_tail")
    )
    return lf.with_columns(joined.alias("name_legal")).drop(
        "_legal_tail", "_legal_head", "_stripped", "_head_done", "_round_done"
    )


def remaining_droppable_tails(lf: pl.LazyFrame, affixes: pl.DataFrame, cfg) -> pl.LazyFrame:
    """Flag `_has_droppable_tail`: records whose `name_core` still ends in a droppable
    affix, i.e. what the `max_strip_rounds` cap actually truncated.

    One round of tail passes only. Re-running the full stripper would also remove a second
    head, and "then from the start once" is the spec's rule rather than a cap artifact, so
    counting that way overstates the cap's effect — it reported 125,132 records on the train
    split, and the report cites this number to justify the cap.
    """
    lf = lf.with_columns(pl.lit("").alias("_legal_tail"), pl.lit(False).alias("_round_done"))
    for n in range(cfg.stage1.suffix.max_tail_tokens, 0, -1):
        lf = _strip_pass(lf, affixes, "tail", n, only_when=~pl.col("_round_done"))
        lf = lf.with_columns((pl.col("_round_done") | pl.col("_stripped")).alias("_round_done"))
    return lf.with_columns(pl.col("_round_done").alias("_has_droppable_tail")).drop(
        "_legal_tail", "_round_done", "_stripped"
    )
