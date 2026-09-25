"""Learned droppable affixes. No country or legal form is named anywhere in the module,
so these tests use invented countries and check the rules, not a word list."""
import polars as pl

from src.stage1_suffixes import (
    candidate_affixes,
    droppable_sets,
    score_droppability,
    score_droppability_labeled,
    score_droppability_unlabeled,
)


class C:  # minimal config stub mirroring cfg.stage1.suffix
    class stage1:
        class suffix:
            min_count, min_share = 2, 0.0005
            max_tail_tokens, max_head_tokens = 3, 2
            droppability_min = 0.3
            unlabeled_max_chars_per_token = 5
            unlabeled_min_distinct_heads = 2


def _names(rows):
    return pl.DataFrame({"country": [r[0] for r in rows], "name_norm": [r[1] for r in rows]})


def test_finds_frequent_tail_ngrams_per_country():
    df = _names([("india", "acme pvt ltd"), ("india", "beta pvt ltd"), ("india", "gamma pvt ltd"),
                 ("us", "delta llc"), ("us", "epsilon llc")])
    out = candidate_affixes(df, C)
    tails = set(out.filter(pl.col("position") == "tail")["affix"].to_list())
    assert "pvt ltd" in tails and "ltd" in tails and "llc" in tails
    india_only = out.filter((pl.col("country") == "india") & (pl.col("affix") == "llc"))
    assert india_only.height == 0          # counted per country, never pooled


def test_an_affix_is_never_the_whole_name():
    """strip_affixes requires len(tokens) > n, so counting a two-token name as its own
    tail bigram would inflate counts with an affix stripping can never remove, and could
    make a whole name look droppable."""
    df = _names([("us", "delta llc")] * 5)
    out = candidate_affixes(df, C)
    assert "delta llc" not in set(out["affix"].to_list())
    assert "llc" in set(out["affix"].to_list())


def test_empty_country_is_processed_as_its_own_group():
    # Review Focus 3: country is an open set that includes "".
    df = _names([("", "alpha ltd"), ("", "beta ltd"), ("", "gamma ltd")])
    out = candidate_affixes(df, C)
    assert "" in set(out["country"].to_list())
    assert "ltd" in set(out.filter(pl.col("country") == "")["affix"].to_list())


def test_rare_affix_is_not_promoted():
    df = _names([("us", "alpha llc"), ("us", "beta llc"), ("us", "gamma oddform")])
    out = candidate_affixes(df, C)
    affixes = set(out["affix"].to_list())
    assert "llc" in affixes and "oddform" not in affixes


def test_labeled_droppability_marks_asymmetric_affix_droppable():
    cands = pl.DataFrame({"country": ["india", "india"], "affix": ["ltd", "traders"],
                          "position": ["tail", "tail"], "n_tokens": [1, 1], "count": [9, 9],
                          "n_distinct_heads": [9, 9]}).cast({"n_tokens": pl.UInt8})
    # "ltd" present on one side only in 3 of the 4 pairs that have it; "traders" on both.
    pairs = pl.DataFrame({
        "country": ["india"] * 5,
        "s1_name": ["a ltd", "b ltd", "c ltd", "d ltd", "e traders"],
        "m_name":  ["a",     "b",     "c",     "d ltd", "e traders"]})
    out = score_droppability_labeled(cands, pairs, C)
    d = dict(zip(out["affix"].to_list(), out["droppable"].to_list()))
    assert d["ltd"] is True and d["traders"] is False
    score = dict(zip(out["affix"].to_list(), out["droppability"].to_list()))
    assert score["ltd"] == 0.75 and score["traders"] == 0.0


def test_labeled_denominator_is_pairs_carrying_the_affix():
    """An affix that is always optional stays droppable however rare it is: dividing by
    all of a country's pairs would just re-measure how common it is."""
    cands = pl.DataFrame({"country": ["x"], "affix": ["ltd"], "position": ["tail"],
                          "n_tokens": [1], "count": [1],
                          "n_distinct_heads": [1]}).cast({"n_tokens": pl.UInt8})
    pairs = pl.DataFrame({
        "country": ["x"] * 4,
        "s1_name": ["a ltd", "b shop", "c cafe", "d store"],
        "m_name":  ["a",     "b shop", "c cafe", "d store"]})
    out = score_droppability_labeled(cands, pairs, C)
    assert out["droppability"].to_list() == [1.0]
    assert out["droppable"].to_list() == [True]


def test_unlabeled_rule_uses_length_and_head_diversity():
    cands = pl.DataFrame({"country": ["france"] * 2, "affix": ["sarl", "restaurant"],
                          "position": ["tail"] * 2, "n_tokens": [1, 1], "count": [50, 50],
                          "n_distinct_heads": [40, 40]}).cast({"n_tokens": pl.UInt8})
    out = score_droppability_unlabeled(cands, C)
    d = dict(zip(out["affix"].to_list(), out["droppable"].to_list()))
    assert d["sarl"] is True            # <=5 chars/token, many distinct heads
    assert d["restaurant"] is False     # descriptor, too long


def test_unlabeled_rule_needs_many_distinct_heads():
    """A short affix stuck to one name is part of that name, not a legal form."""
    cands = pl.DataFrame({"country": ["x"], "affix": ["cafe"], "position": ["tail"],
                          "n_tokens": [1], "count": [50],
                          "n_distinct_heads": [1]}).cast({"n_tokens": pl.UInt8})
    assert score_droppability_unlabeled(cands, C)["droppable"].to_list() == [False]


def test_country_without_labels_falls_back_to_the_unlabeled_rule():
    """France is in test and never in train. Routing is by which countries have pairs,
    never by country name."""
    cands = pl.DataFrame({
        "country": ["india", "france"], "affix": ["ltd", "sarl"],
        "position": ["tail", "tail"], "n_tokens": [1, 1], "count": [9, 9],
        "n_distinct_heads": [9, 9]}).cast({"n_tokens": pl.UInt8})
    pairs = pl.DataFrame({"country": ["india"] * 2,
                          "s1_name": ["a ltd", "b ltd"], "m_name": ["a", "b"]})
    out = score_droppability(cands, pairs, C)
    rule = dict(zip(out["country"].to_list(), out["rule"].to_list()))
    assert rule == {"india": "labeled", "france": "unlabeled"}
    drop = dict(zip(out["country"].to_list(), out["droppable"].to_list()))
    assert drop["india"] is True and drop["france"] is True


def test_no_labels_at_all_uses_the_unlabeled_rule_everywhere():
    cands = pl.DataFrame({"country": ["x"], "affix": ["sarl"], "position": ["tail"],
                          "n_tokens": [1], "count": [9],
                          "n_distinct_heads": [9]}).cast({"n_tokens": pl.UInt8})
    out = score_droppability(cands, None, C)
    assert out["rule"].to_list() == ["unlabeled"]


def test_droppable_sets_are_keyed_by_country_and_position():
    affixes = pl.DataFrame({
        "country": ["india", "india", "india", "france"],
        "affix": ["ltd", "pvt ltd", "ms", "sarl"],
        "position": ["tail", "tail", "head", "tail"],
        "droppable": [True, True, True, False]})
    out = droppable_sets(affixes)
    assert out["india"]["tail"] == frozenset({"ltd", "pvt ltd"})
    assert out["india"]["head"] == frozenset({"ms"})
    assert "france" not in out                       # nothing droppable there
    assert out["india"]["head"] != out["india"]["tail"]


def test_country_whose_names_are_all_short_yields_no_affixes():
    """A dynamic-length slice over an empty frame produces a null-dtype column that
    list.join rejects. Real data reaches this for any country with only short names."""
    df = _names([("x", "solo"), ("x", "two words"), ("x", "solo")])
    out = candidate_affixes(df, C)
    assert "solo" not in set(out["affix"].to_list())
    assert out.filter(pl.col("n_tokens") > 1).height == 0


def test_single_token_names_only_is_not_an_error():
    df = _names([("x", "alpha"), ("x", "beta")])
    assert candidate_affixes(df, C).height == 0


def test_labeled_scoring_when_no_pair_is_long_enough():
    cands = pl.DataFrame({"country": ["x"], "affix": ["ltd"], "position": ["tail"],
                          "n_tokens": [1], "count": [2],
                          "n_distinct_heads": [2]}).cast({"n_tokens": pl.UInt8})
    pairs = pl.DataFrame({"country": ["x"], "s1_name": ["solo"], "m_name": ["solo"]})
    out = score_droppability_labeled(cands, pairs, C)
    assert out["droppable"].to_list() == [False]
