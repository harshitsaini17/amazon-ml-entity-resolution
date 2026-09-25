"""Address informativeness tiers and name commonness.

The tier is not a score, it is a statement about how much the address can be trusted to
identify a business. "near the big mall" and "12 Rue de la Paix 75002" are both addresses;
only one of them can distinguish two neighbours. Stage 2b weights the address cosine by
this, so a vague address cannot outvote a name.

Nothing here names a country or a language. Landmark words come from config, and the
country's own tokens are excluded by matching the row's own country value, so an unseen
country needs no code change (H4, H9).
"""
from __future__ import annotations

import polars as pl

TIERS = ("empty", "vague", "partial", "clear")


def has_landmark(addr: pl.Expr, words: list[str]) -> pl.Expr:
    """True when the address leans on a landmark instead of locating itself.

    Word-bounded so "nearby" is not a landmark and "front" does not match "frontier".
    """
    if not words:
        return pl.lit(False)
    return addr.fill_null("").str.contains(rf"\b(?:{_landmark_alternation(words)})\b")


def _landmark_alternation(words: list[str]) -> str:
    """Longest-first so a word that is a prefix of another cannot shadow it."""
    return "|".join(sorted(map(pl.escape_regex, words), key=len, reverse=True))


def content_token_count(addr: pl.Expr, words: list[str], country: pl.Expr) -> pl.Expr:
    """Tokens that actually say where this business is.

    The spec defines these as address tokens that are neither landmark words nor the
    country name. Landmark words say "it is beside something else" and a country name is
    true of millions of businesses, so neither narrows anything down; counting them would
    push a thin address over the thresholds.

    Computed by inclusion-exclusion, because the two exclusions can overlap: "cote" is a
    landmark word *and* a token of "cote d ivoire", so subtracting both counts removes it
    twice and "rue cote d ivoire" scores 0 content tokens instead of 1. Undercounting
    biases addresses toward `vague`, which makes Stage 2b distrust an address it should
    trust. Every term uses a static pattern, since Polars rejects a per-row pattern.

    Repetition is counted, not collapsed: `list.set_difference` would dedupe and score
    "mg road road" as 2 tokens.
    """
    tokens = addr.fill_null("")
    total = tokens.str.split(" ").list.eval(
        pl.element().filter(pl.element().str.len_chars() > 0)
    ).list.len()

    if not words:
        landmark_hits = pl.lit(0)
        landmarks_in_country = pl.lit(0)
    else:
        alternation = _landmark_alternation(words)
        landmark_hits = tokens.str.count_matches(rf"\b(?:{alternation})\b")
        # Static pattern over the country column: how many of its own tokens are landmark
        # words. This is the size of the overlap, per row, without a dynamic pattern.
        landmarks_in_country = country.fill_null("").str.count_matches(
            rf"\b(?:{alternation})\b"
        )

    country_str = country.fill_null("")
    country_tokens = country_str.str.split(" ").list.len()
    # Guarded: an empty country makes the pattern \b\b, which matches at every boundary
    # in the string (6 times in a 3-token address, measured), and would subtract phantom
    # tokens from every row whose country is missing — an open-set value the spec requires.
    phrase_hits = (
        pl.when(country_str.str.len_chars() > 0)
        .then(tokens.str.count_matches(pl.lit(r"\b") + country_str + pl.lit(r"\b")))
        .otherwise(0)
    )
    country_hits = phrase_hits * country_tokens
    overlap = phrase_hits * landmarks_in_country

    # Clipped only as a backstop; the overlap term is what keeps this from going negative.
    return (total - landmark_hits - country_hits + overlap).clip(lower_bound=0)


def assign_tier(cfg) -> pl.Expr:
    """empty | vague | partial | clear, tested in that order.

    Reads the frame's standard column names (`address_norm`, `house_number`,
    `postcode_guess`, `country`), so it takes no frame: the plan's signature passed one
    that the body never looks at, which reads as though the columns were configurable.

    `clear` means: a house number, enough content to place it, and either a postcode or
    noticeably more content standing in for one. `vague` means: no digits at all, and
    either a landmark crutch or too little content to distinguish anything. Everything
    else is `partial` — usable, not decisive.
    """
    t = cfg.stage1.tier
    words = list(cfg.stage1.landmark_words)

    addr = pl.col("address_norm")
    content = content_token_count(addr, words, pl.col("country"))
    is_empty = addr.is_null() | (addr.str.len_chars() == 0)
    has_digit = addr.fill_null("").str.contains(r"\d")

    is_clear = (
        pl.col("house_number").is_not_null()
        & (content >= t.clear_min_content_tokens)
        & (
            pl.col("postcode_guess").is_not_null()
            | (content >= t.clear_min_content_tokens_no_postcode)
        )
    )
    is_vague = ~has_digit & (
        has_landmark(addr, words) | (content <= t.vague_max_content_tokens)
    )

    return (
        pl.when(is_empty).then(pl.lit("empty"))
        .when(is_clear).then(pl.lit("clear"))
        .when(is_vague).then(pl.lit("vague"))
        .otherwise(pl.lit("partial"))
    )


def add_name_freq(df: pl.DataFrame | pl.LazyFrame) -> pl.DataFrame | pl.LazyFrame:
    """`name_freq` (how common this core name is in its country, all sources) and
    `name_freq_s1` (the same among S1 records only).

    Per country, because "national" is common in one country and rare in another, and a
    global count would let the largest country define what "common" means everywhere.
    A common name means the name alone cannot identify the business, so Stage 2b leans
    on the address instead.

    Lazy in, lazy out: Stage 1 passes a LazyFrame so 12.5M rows can be grouped and joined
    by the streaming engine, which is the only way this fits in the available memory.
    """
    keys = ["country", "name_core"]
    overall = df.group_by(keys).agg(pl.len().alias("name_freq"))
    s1_only = (
        df.filter(pl.col("source") == 1)
        .group_by(keys)
        .agg(pl.len().alias("name_freq_s1"))
    )
    return (
        df.join(overall, on=keys, how="left")
        .join(s1_only, on=keys, how="left")
        .with_columns(
            pl.col("name_freq").fill_null(0).cast(pl.UInt32),
            pl.col("name_freq_s1").fill_null(0).cast(pl.UInt32),
        )
    )
