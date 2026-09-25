"""Stage 1 normalization. Only language-independent logic plus small config word lists,
so it behaves the same on a country never seen in train (H4).

Two engine facts shape everything here, both verified against the installed Polars
rather than assumed:

1. Polars uses the Rust `regex` crate, which has no look-behind or look-ahead. Token
   boundaries use `\\b`, which is Unicode-aware and works for Devanagari too.
2. `\\p{M}` (combining marks) is neither `\\p{L}` nor `\\p{N}`. Any "keep letters and
   numbers" class silently deletes the vowel signs that carry meaning in Indic scripts,
   so the class has to keep marks as well.
"""
from __future__ import annotations

import re

import polars as pl

# Keep marks: dropping them turns "शर्मा ट्रेडर्स" into "शर म ट र डर स", which both
# mangles the word and splits it into tokens that were never there. 45% of the S2 India
# rows are in native script, and 6.92% of true pairs pair a Latin S1 name with a
# non-Latin match name, so this class decides whether those are reachable at all.
NON_ALNUM = r"[^\p{L}\p{N}\p{M}]+"

# Strip marks only where the base letter is Latin, so "Café" folds to "cafe" while Indic
# vowel signs survive. A bare `\p{M}+` removal would damage every non-Latin script.
LATIN_MARKS = r"(\p{Latin})\p{M}+"

# Longest-first so "xviii" cannot be matched as "xvii" + stray "i".
ROMAN_I_TO_XX = (
    r"(?:xx|xix|xviii|xvii|xvi|xv|xiv|xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i)"
)

POSTCODE_LENGTHS = [5, 6]
HOUSE_NUMBER_MAX_DIGITS = 4


def _fold(expr: pl.Expr) -> pl.Expr:
    """NFKD, drop Latin-only combining marks, casefold. Shared by text and country so
    the two can never disagree about what counts as the same string."""
    return (
        expr.fill_null("")
        .str.normalize("NFKD")
        .str.replace_all(LATIN_MARKS, "${1}")
        .str.to_lowercase()
    )


def normalize_text(expr: pl.Expr) -> pl.Expr:
    """NFKD, drop Latin marks, casefold, & -> and, non-alphanumeric -> space, collapse."""
    return (
        _fold(expr)
        .str.replace_all("&", " and ")
        .str.replace_all(NON_ALNUM, " ")
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )


def normalize_country(expr: pl.Expr) -> pl.Expr:
    """H9. Orthographic folding only: values that become identical merge, and nothing is
    merged on meaning. "fr" stays distinct from "france", because deciding those are the
    same country is exactly the closed-set assumption the spec forbids, and a missing
    country is its own open-set value ("") rather than an error.

    Deliberately the same folding as `normalize_text`, including punctuation. Country is
    the blocking key for candidate search, and the two directions of error are not
    symmetric: one country written two ways lands in two blocks and loses those matches
    for good, while two countries sharing a block only adds a few distractors that the
    scorer can still reject. Folding accents but keeping apostrophes would be
    inconsistent about the same class of noise, so "Cote d'Ivoire" and "Cote d Ivoire"
    block together. No two distinct countries differ only in punctuation.
    """
    return normalize_text(expr)


def apply_abbrev(expr: pl.Expr, mapping: dict[str, str]) -> pl.Expr:
    """Whole-token replacement, applied identically to both sides so direction cannot
    matter. `\\b` instead of look-around: the Rust engine rejects look-around, and the
    text is already reduced to letters, digits, marks and single spaces."""
    out = expr
    for src, dst in sorted(mapping.items()):
        # Escaped: these keys come from YAML, and an abbreviation containing a regex
        # metacharacter ("s.a." is a plausible thing for someone to add) would otherwise
        # match any character in that position and replace text it should not.
        out = out.str.replace_all(rf"\b{re.escape(src)}\b", dst, literal=False)
    return out.str.replace_all(r"\s+", " ").str.strip_chars()


def extract_numbers(addr: pl.Expr) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    """(digit_groups, postcode_guess, house_number).

    Deliberately not aliased: the expressions keep their root column name so a caller can
    `df.select(pc)` and read the result under the original column, and any alias is the
    caller's choice. A postcode is the last 5- or 6-digit run; anything shorter is not a
    postcode, so "45a 1234" yields None rather than "1234".
    """
    groups = addr.fill_null("").str.extract_all(r"\d+")
    digit_groups = groups
    postcode = groups.list.eval(
        pl.element().filter(pl.element().str.len_chars().is_in(POSTCODE_LENGTHS))
    ).list.last()
    house = groups.list.eval(
        pl.element().filter(pl.element().str.len_chars() <= HOUSE_NUMBER_MAX_DIGITS)
    ).list.first()
    return digit_groups, postcode, house


def extract_name_numerals(name: pl.Expr) -> pl.Expr:
    """Digits plus standalone roman numerals I-XX. `\\b` stops "ivory" matching "iv" and
    "unit" matching "i", which a bare alternation would do."""
    return name.fill_null("").str.extract_all(rf"\b(?:\d+|{ROMAN_I_TO_XX})\b")


def strip_affixes(
    name: str,
    droppable_tails: frozenset[str],
    droppable_heads: frozenset[str],
) -> tuple[str, str]:
    """Split a name into (core, legal): strip droppable tail n-grams repeatedly, longest
    first, then heads once.

    Never returns an empty core (G1.2). A name that is nothing but a legal form, like
    "limited" or "sarl", keeps its full name as the core: an empty core would match
    every other empty core and produce false positives, which cost double.
    """
    tokens = name.split()
    removed: list[str] = []

    changed = True
    while changed and tokens:
        changed = False
        for n in (3, 2, 1):
            if len(tokens) > n and " ".join(tokens[-n:]) in droppable_tails:
                removed = tokens[-n:] + removed
                tokens = tokens[:-n]
                changed = True
                break

    for n in (2, 1):
        if len(tokens) > n and " ".join(tokens[:n]) in droppable_heads:
            removed = tokens[:n] + removed
            tokens = tokens[n:]
            break

    if not tokens:
        return name, " ".join(removed)
    return " ".join(tokens), " ".join(removed)


# Spec section 8, in order. Written out rather than inferred from the frame so a column
# added by accident cannot silently enter a frozen contract that Phase B builds on.
NORM_COLUMNS = [
    "entity_id", "source", "country", "name_norm", "name_core", "name_legal",
    "name_numerals", "address_norm", "digit_groups", "postcode_guess", "house_number",
    "addr_tier", "addr_landmark", "name_freq", "name_freq_s1",
]


def normalized_records(cfg, split: str, mode: str) -> pl.LazyFrame:
    """All three sources, normalized, lazy. No affixes, tiers or frequencies yet.

    Lazy throughout: the real split is 12.5M rows and this machine has ~4 GB of RAM free
    with no free swap, so nothing here may collect.
    """
    from pathlib import Path

    adir = Path(cfg.paths.artifacts) / split
    parts = []
    for source in (1, 2, 3):
        lf = pl.scan_parquet(adir / f"raw_s{source}.parquet")
        if mode == "dev":
            # Deterministic prefix, not a random sample: entity_id is sorted, so a prefix
            # keeps the S1 ids contiguous and the same rows appear on every re-run.
            lf = lf.head(cfg.dev.n_queries)
        parts.append(lf)

    name_abbrev = dict(cfg.stage1.name_abbrev.raw)
    addr_abbrev = dict(cfg.stage1.addr_abbrev.raw)

    return pl.concat(parts).select(
        pl.col("entity_id"),
        pl.col("source"),
        normalize_country(pl.col("country_raw")).alias("country"),
        apply_abbrev(normalize_text(pl.col("name_raw")), name_abbrev).alias("name_norm"),
        apply_abbrev(normalize_text(pl.col("address_raw")), addr_abbrev).alias("address_norm"),
    )


def _true_pairs(cfg, split: str, records: pl.LazyFrame) -> pl.LazyFrame | None:
    """(country, s1_name, m_name) for every true pair, or None when the split has no labels.

    Test has no labels and never will; asking for them is what would make a country a
    closed set, so the absence is a normal path rather than an error.
    """
    from pathlib import Path

    links_path = Path(cfg.paths.artifacts) / split / "gt_links.parquet"
    if not links_path.exists():
        return None

    names = records.select("entity_id", "country", "name_norm")
    return (
        pl.scan_parquet(links_path)
        .join(names.rename({"entity_id": "s1_id", "name_norm": "s1_name"}),
              on="s1_id", how="inner")
        .join(names.select(pl.col("entity_id").alias("match_id"),
                          pl.col("name_norm").alias("m_name")),
              on="match_id", how="inner")
        .select("country", "s1_name", "m_name")
    )


def label_pairs_for(cfg, split: str, mode: str) -> tuple[pl.LazyFrame | None, str]:
    """The true pairs that should judge this split's affixes, and where they came from.

    A split's own labels when it has them; otherwise train's. The spec splits the rule by
    whether a *country* has labels ("countries without labels (test-only)"), not by which
    split is being processed, and every country in test except France also appears in
    train. Judging all of test by the label-free shape rule strips real name words: it
    took "jones" off "jones le and salvo" and "east" off "east management ltd partners",
    because both are short and attach to many names. Those tokens then cannot match, and a
    wrongly stripped word costs precision, which the metric weights double.

    France still reaches the shape rule, because `score_droppability` routes per country by
    which countries actually have pairs — so no country is named anywhere in this decision.
    """
    own = _true_pairs(cfg, split, normalized_records(cfg, split, mode))
    if own is not None:
        return own, split

    from pathlib import Path

    train_links = Path(cfg.paths.artifacts) / "train" / "gt_links.parquet"
    if not train_links.exists():
        # Loud rather than silent: falling through to the shape rule for every country is
        # exactly the bug above, and it would look like a successful run.
        raise FileNotFoundError(
            f"{train_links} is missing, so the affixes for split {split!r} would be judged "
            "by shape alone for every country, stripping real name words. Run stage 0 for "
            "train first."
        )
    return _true_pairs(cfg, "train", normalized_records(cfg, "train", mode)), "train"


def run(cfg, split: str, mode: str) -> dict:
    """Stage 1: write `artifacts/{split}/norm.parquet` (spec section 8).

    Three streaming passes, because `name_freq` counts records sharing a `name_core` and so
    cannot be known until every core exists. Pass 1 learns the affixes, pass 2 writes the
    per-record columns, pass 3 joins the frequencies. Each pass streams; the intermediate
    is a file rather than a frame in memory.
    """
    from pathlib import Path

    from src.io_utils import sink_parquet, step, write_parquet
    from src.stage1_address_quality import add_name_freq, assign_tier, has_landmark
    from src.stage1_suffixes import (
        candidate_affixes, labeled_countries_in, remaining_droppable_tails,
        score_droppability, strip_affixes_frame,
    )

    adir = Path(cfg.paths.artifacts) / split
    meta = {"config_hash": cfg.hash, "stage": "1", "split": split, "mode": mode}
    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash}

    records = normalized_records(cfg, split, mode)

    # Pass 0: materialize the label pairs to a file first. `score_droppability_labeled`
    # walks the pairs plan 10 times (3 tail sizes + 2 head sizes, two sides each), and the
    # plan is a double join of 7.6M links against 12.5M normalized names — recomputing that
    # ten times dominates the stage. Scanning a file also makes `with_row_index` read the
    # same row order on both sides by construction, rather than relying on a lazy plan
    # producing identical order on every traversal.
    pairs_lf, label_source = label_pairs_for(cfg, split, mode)
    pairs_path = adir / "pairs_tmp.parquet"
    pairs = None
    if pairs_lf is not None:
        with step(f"stage1 label pairs split={split} from={label_source}"):
            sink_parquet(pairs_lf, pairs_path, metadata=meta)
        pairs = pl.scan_parquet(pairs_path)
        metrics["label_pairs"] = int(pairs.select(pl.len()).collect().item())

    # Pass 1: learn droppable affixes (H4). Both results are small.
    # The labeled-country set is computed once and given to both calls, so the rule that
    # judges a country and the statistics measured for it cannot disagree.
    labeled = labeled_countries_in(pairs)
    metrics["labeled_countries"] = len(labeled)
    with step(f"stage1 affixes split={split}"):
        cands = candidate_affixes(
            records.select("country", "name_norm"), cfg, labeled_countries=labeled
        )
        affixes = score_droppability(cands, pairs, cfg, labeled_countries=labeled)
        write_parquet(affixes, adir / "affixes.parquet", metadata=meta)
    pairs_path.unlink(missing_ok=True)

    metrics["affixes"] = {
        "label_source": label_source,
        "candidates": int(affixes.height),
        "droppable": int(affixes["droppable"].sum()),
        "countries": int(affixes["country"].n_unique()),
        "by_rule": {
            rule: int(n) for rule, n in zip(
                affixes["rule"].value_counts()["rule"].to_list(),
                affixes["rule"].value_counts()["count"].to_list(),
            )
        } if "rule" in affixes.columns else {},
        "countries_by_rule": {
            rule: int(n) for rule, n in zip(
                affixes.group_by("rule").agg(pl.col("country").n_unique().alias("n"))["rule"].to_list(),
                affixes.group_by("rule").agg(pl.col("country").n_unique().alias("n"))["n"].to_list(),
            )
        } if "rule" in affixes.columns else {},
    }

    # Pass 2: per-record columns. `strip_affixes_frame` joins the affix table directly,
    # and the counts reported above come from that same table, so what is reported is what
    # was applied.
    words = list(cfg.stage1.landmark_words)
    digit_groups, postcode, house = extract_numbers(pl.col("address_norm"))

    pre = strip_affixes_frame(records.lazy(), affixes, cfg).with_columns(
        extract_name_numerals(pl.col("name_norm")).alias("name_numerals"),
        digit_groups.alias("digit_groups"),
        postcode.alias("postcode_guess"),
        house.alias("house_number"),
    ).with_columns(
        assign_tier(cfg).alias("addr_tier"),
        has_landmark(pl.col("address_norm"), words).alias("addr_landmark"),
    )

    pre_path = adir / "norm_pre.parquet"
    with step(f"stage1 records split={split}"):
        sink_parquet(pre, pre_path, metadata=meta)

    # Pass 3: frequencies, then the frozen column set in order.
    #
    # Sorted, because the spec requires sorted output and identical bytes on a re-run. The
    # `add_name_freq` joins do not preserve input order under the streaming engine, so two
    # runs produced the same 12.5M rows in different orders and different files (verified:
    # same rows ignoring order, different md5). `entity_id` is unique across all three
    # sources within a split (G0.3), so it is a total order and the sort is fully determined.
    with step(f"stage1 name_freq split={split}"):
        scanned = pl.scan_parquet(pre_path)
        out = add_name_freq(scanned).select(NORM_COLUMNS).sort("entity_id")
        sink_parquet(out, adir / "norm.parquet", metadata=meta)

    final = pl.scan_parquet(adir / "norm.parquet")
    counts = final.select(
        pl.len().alias("rows"),
        (pl.col("name_core") == pl.col("name_norm")).sum().alias("core_equals_norm"),
        (pl.col("name_legal").str.len_chars() > 0).sum().alias("stripped"),
        (pl.col("name_core").str.len_chars() == 0).sum().alias("empty_core"),
        pl.col("country").n_unique().alias("countries"),
    ).collect()
    metrics["rows"] = int(counts["rows"].item())
    metrics["rows_in"] = int(records.select(pl.len()).collect().item())
    metrics["stripped"] = int(counts["stripped"].item())
    metrics["empty_core"] = int(counts["empty_core"].item())
    metrics["countries"] = int(counts["countries"].item())

    tiers = final.group_by("addr_tier").agg(pl.len().alias("n")).collect()
    metrics["addr_tier"] = {
        t: int(n) for t, n in zip(tiers["addr_tier"].to_list(), tiers["n"].to_list())
    }

    # How many records still carried a droppable tail when the round cap was reached. If
    # this is not 0 the cap is changing output, and the report has to say so rather than
    # leave `max_strip_rounds` looking like a free parameter.
    residual = (
        remaining_droppable_tails(
            final.select("country", pl.col("name_core").alias("name_core")), affixes, cfg
        )
        .select(pl.col("_has_droppable_tail").sum())
        .collect()
        .item()
    )
    metrics["strip_cap_residual"] = int(residual)

    pre_path.unlink(missing_ok=True)
    return metrics
