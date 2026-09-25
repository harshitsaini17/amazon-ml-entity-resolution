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
