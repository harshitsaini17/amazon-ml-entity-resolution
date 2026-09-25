"""`strip_affixes_frame` must agree with `strip_affixes` on random input.

Stage 1 cannot call the scalar function: 12.5M rows through a Python UDF will not run in
the memory this machine has. So the vectorized version is what production uses, and the
scalar one — already covered by test_suffixes.py — is the reference it is checked against.
A differential test is the only thing that keeps the two from drifting apart, since the
vectorized form expresses the same rule in static regex and joins rather than a loop.

Invented countries and tokens throughout: nothing here asserts a fact about a real country.
"""
from __future__ import annotations

import random

import polars as pl
import pytest

from src.stage1_suffixes import droppable_sets, strip_affixes_frame
from src.stage1_normalize import strip_affixes

COUNTRIES = ["zedland", "quixia", ""]
DROP_TAILS = {1: ["ltd", "vof"], 2: ["pvt ltd", "and co"], 3: ["a b c"]}
DROP_HEADS = {1: ["the"], 2: ["groupe de"]}
KEEP = ["traders", "restaurant", "shree", "ram", "alpha", "beta", "the", "ltd"]


def _affix_rows() -> pl.DataFrame:
    rows = []
    for country in COUNTRIES:
        for n, affixes in DROP_TAILS.items():
            for a in affixes:
                rows.append((country, a, "tail", n, True))
        for n, affixes in DROP_HEADS.items():
            for a in affixes:
                rows.append((country, a, "head", n, True))
        # Frequent but not droppable: these must survive, and they are why the join
        # filters on `droppable` rather than on presence in the table.
        rows.append((country, "traders", "tail", 1, False))
        rows.append((country, "restaurant", "tail", 1, False))
    return pl.DataFrame(
        rows, schema=["country", "affix", "position", "n_tokens", "droppable"],
        orient="row",
    ).with_columns(pl.col("n_tokens").cast(pl.UInt8))


class _Cfg:
    class stage1:
        class suffix:
            max_tail_tokens = 3
            max_head_tokens = 2
            # High enough that the cap is not what is under test here; the cap itself is
            # pinned by test_strip_rounds_cap_is_respected below.
            max_strip_rounds = 6


def _random_names(n: int, seed: int = 42) -> pl.DataFrame:
    rng = random.Random(seed)
    names, countries = [], []
    pool = KEEP + [a for group in DROP_TAILS.values() for a in group] \
                + [a for group in DROP_HEADS.values() for a in group]
    for _ in range(n):
        k = rng.randint(1, 6)
        names.append(" ".join(rng.choice(pool) for _ in range(k)))
        countries.append(rng.choice(COUNTRIES))
    return pl.DataFrame({"country": countries, "name_norm": names})


def _scalar(df: pl.DataFrame, affixes: pl.DataFrame) -> pl.DataFrame:
    sets = droppable_sets(affixes)
    empty: frozenset[str] = frozenset()
    cores, legals = [], []
    for country, name in zip(df["country"].to_list(), df["name_norm"].to_list()):
        per = sets.get(country, {})
        core, legal = strip_affixes(name, per.get("tail", empty), per.get("head", empty))
        cores.append(core)
        legals.append(legal)
    return df.with_columns(
        pl.Series("name_core", cores), pl.Series("name_legal", legals)
    )


def _vector(df: pl.DataFrame, affixes: pl.DataFrame, cfg=_Cfg) -> pl.DataFrame:
    return (
        strip_affixes_frame(df.lazy().with_row_index("_i"), affixes, cfg)
        .collect()
        .sort("_i")
        .drop("_i")
    )


def test_vectorized_stripping_matches_the_scalar_reference_on_random_names():
    df = _random_names(600)
    affixes = _affix_rows()
    expected = _scalar(df, affixes).select("name_core", "name_legal")
    actual = _vector(df, affixes).select("name_core", "name_legal")
    mismatches = df.with_columns(
        expected["name_core"].alias("e_core"), expected["name_legal"].alias("e_legal"),
        actual["name_core"].alias("a_core"), actual["name_legal"].alias("a_legal"),
    ).filter((pl.col("e_core") != pl.col("a_core")) | (pl.col("e_legal") != pl.col("a_legal")))
    assert mismatches.height == 0, mismatches.head(10).to_dicts()


def test_core_is_never_empty_and_never_gains_tokens():
    df = _random_names(600)
    out = _vector(df, _affix_rows())
    assert out.filter(pl.col("name_core").str.len_chars() == 0).height == 0
    grew = out.filter(
        pl.col("name_core").str.count_matches(r"\S+")
        > pl.col("name_norm").str.count_matches(r"\S+")
    )
    assert grew.height == 0, grew.head(5).to_dicts()


def test_row_count_is_preserved_even_when_an_affix_table_has_duplicates():
    # A duplicated (country, affix) row would fan out the join and break G1.1.
    affixes = pl.concat([_affix_rows(), _affix_rows()])
    df = _random_names(200)
    assert _vector(df, affixes).height == df.height


def test_no_droppable_affixes_leaves_names_untouched():
    affixes = _affix_rows().with_columns(pl.lit(False).alias("droppable"))
    df = _random_names(100)
    out = _vector(df, affixes)
    assert out["name_core"].to_list() == df["name_norm"].to_list()
    assert out["name_legal"].to_list() == [""] * df.height


def test_head_is_stripped_even_when_no_tail_affix_is_droppable():
    # Regression: the no-droppable-affix fast path used to leave the `_stripped` flag
    # stale, so a tail strip could mark the head pass done and heads were never removed.
    affixes = _affix_rows().with_columns(
        pl.when(pl.col("position") == "tail").then(False)
        .otherwise(pl.col("droppable")).alias("droppable")
    )
    df = pl.DataFrame({"country": ["zedland"], "name_norm": ["the alpha traders"]})
    out = _vector(df, affixes)
    assert out["name_core"].to_list() == ["alpha traders"]
    assert out["name_legal"].to_list() == ["the"]


def test_empty_name_survives_without_error():
    df = pl.DataFrame({"country": ["zedland", ""], "name_norm": ["", "ltd"]})
    out = _vector(df, _affix_rows())
    # "ltd" is a whole name: stripping would empty it, so it is kept (G1.2 fallback).
    assert out["name_core"].to_list() == ["", "ltd"]
    assert out["name_legal"].to_list() == ["", ""]


def test_strip_rounds_cap_is_respected():
    """The cap is a real limit, not a formality: a name whose tail is droppable more times
    than the cap allows keeps the remainder. Stage 1 reports how many records hit this."""
    class OneRound(_Cfg):
        class stage1:
            class suffix:
                max_tail_tokens = 3
                max_head_tokens = 2
                max_strip_rounds = 1

    df = pl.DataFrame({"country": ["zedland"], "name_norm": ["alpha ltd vof ltd vof"]})
    capped = _vector(df, _affix_rows(), OneRound)["name_core"].item()
    uncapped = _vector(df, _affix_rows())["name_core"].item()
    assert uncapped == "alpha"
    assert capped != uncapped
    assert capped.startswith("alpha")


def test_residual_counts_only_tails_the_cap_truncated():
    """Regression: the residual was measured by re-running the whole stripper, which also
    removes a second head. "Heads once" is the spec's rule, not a cap artifact, so that
    counted by-design behavior as cap truncation — 125,132 records on the train split, a
    number the report cites to justify `max_strip_rounds`."""
    from src.stage1_suffixes import remaining_droppable_tails

    class OneRound(_Cfg):
        class stage1:
            class suffix:
                max_tail_tokens = 3
                max_head_tokens = 2
                max_strip_rounds = 1

    affixes = _affix_rows()
    # "the alpha ltd vof": one round strips "vof"; "ltd" remains -> genuine cap residual.
    # "the alpha traders": nothing droppable at the tail, though "the" is a droppable head,
    # which must not be counted here.
    df = pl.DataFrame({"country": ["zedland", "zedland"],
                       "name_norm": ["the alpha ltd vof", "the alpha traders"]})
    stripped = _vector(df, affixes, OneRound)
    flags = (
        remaining_droppable_tails(
            stripped.lazy().select("country", "name_core"), affixes, OneRound
        )
        .collect()["_has_droppable_tail"]
        .to_list()
    )
    assert flags == [True, False]
