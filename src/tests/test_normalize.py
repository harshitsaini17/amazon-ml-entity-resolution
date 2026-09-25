"""Stage 1 normalization primitives.

The text here is the input to every cosine similarity in Stage 2, so a silent change in
what these produce moves every downstream number. Several tests pin behaviour that the
Polars regex engine gets wrong if written the obvious way.
"""
import polars as pl

from src.stage1_normalize import (
    apply_abbrev,
    extract_name_numerals,
    extract_numbers,
    normalize_country,
    normalize_text,
    strip_affixes,
)

DEVANAGARI = "शर्मा ट्रेडर्स"


def _norm(values):
    return pl.DataFrame({"x": values}).select(normalize_text(pl.col("x")))["x"].to_list()


def test_accents_case_and_punctuation():
    assert _norm(["Café  MÜLLER, S.A.!"]) == ["cafe muller s a"]


def test_ampersand_becomes_and():
    assert _norm(["Smith & Sons"]) == ["smith and sons"]


def test_digits_are_kept():
    assert _norm(["Shop 24/7 #12"]) == ["shop 24 7 12"]


def test_non_latin_script_survives_unchanged():
    """Combining marks are neither \\p{L} nor \\p{N}, so a "keep letters and numbers"
    class deletes Indic vowel signs: this input came out as "शर म ट र डर स", both mangled
    and split into tokens that were never there. 45% of the S2 India rows are in native
    script and 6.92% of true pairs are Latin-name-to-non-Latin-name, so this decides
    whether those pairs are reachable at all."""
    assert _norm([DEVANAGARI]) == [DEVANAGARI]


def test_latin_accents_fold_while_marks_elsewhere_are_kept():
    """Both halves of the same rule: strip marks after Latin bases only."""
    assert _norm([f"Café {DEVANAGARI}"]) == [f"cafe {DEVANAGARI}"]


def test_empty_and_null_text_become_empty_string():
    assert _norm([None, "", "   ", "!!!"]) == ["", "", "", ""]


def test_country_normalization_merges_only_identical_forms():
    df = pl.DataFrame({"c": ["  France ", "france", "FRANCE", "FR", "Indé", None]})
    got = df.select(normalize_country(pl.col("c")))["c"].to_list()
    assert got[:3] == ["france", "france", "france"]
    assert got[3] == "fr"          # never auto-merged with "france"
    assert got[4] == "inde"
    assert got[5] == ""            # missing country is its own open-set value


def test_country_normalization_keeps_an_unseen_country_intact():
    """Country is an open set: a value never seen in train must pass through, not be
    mapped to a known one or dropped."""
    got = pl.DataFrame({"c": ["Côte d'Ivoire", "日本"]}).select(
        normalize_country(pl.col("c")))["c"].to_list()
    assert got == ["cote d ivoire", "日本"]


def test_country_punctuation_variants_block_together():
    """Country is the blocking key, and the two errors are not symmetric: one country
    written two ways lands in two blocks and loses those matches for good, while two
    countries sharing a block only adds distractors the scorer can reject."""
    got = pl.DataFrame({"c": ["Côte d'Ivoire", "Cote d Ivoire", "COTE-D-IVOIRE"]}).select(
        normalize_country(pl.col("c")))["c"].to_list()
    assert len(set(got)) == 1


def test_country_normalization_does_not_merge_distinct_countries():
    got = pl.DataFrame({"c": ["India", "Indonesia", "US", "Australia"]}).select(
        normalize_country(pl.col("c")))["c"].to_list()
    assert len(set(got)) == 4


def test_abbrev_map_applies_per_token_only():
    df = pl.DataFrame({"x": ["acme limited company", "unlimited co"]})
    got = df.select(apply_abbrev(pl.col("x"), {"limited": "ltd", "company": "co"}))["x"].to_list()
    assert got == ["acme ltd co", "unlimited co"]     # "unlimited" untouched


def test_abbrev_is_order_independent():
    """Applied identically to both sides, so a mapping that chains must not depend on
    dict order."""
    mapping = {"avenue": "ave", "av": "ave"}
    got = pl.DataFrame({"x": ["12 avenue road", "12 av road"]}).select(
        apply_abbrev(pl.col("x"), mapping))["x"].to_list()
    assert got == ["12 ave road", "12 ave road"]


def test_number_extraction():
    df = pl.DataFrame({"a": ["12 mg road bengaluru 560001", "no digits here", "45a 1234"]})
    dg, pc, hn = extract_numbers(pl.col("a"))
    out = df.select(dg.alias("dg"), pc.alias("pc"), hn.alias("hn"))
    assert out["dg"].to_list() == [["12", "560001"], [], ["45", "1234"]]
    # "1234" is 4 digits, so it is not a postcode: the 5-or-6 rule is the whole point.
    assert out["pc"].to_list() == ["560001", None, None]
    assert out["hn"].to_list() == ["12", None, "45"]


def test_postcode_requires_five_or_six_digits():
    df = pl.DataFrame({"a": ["plot 7 sector 9"]})
    _, pc, _ = extract_numbers(pl.col("a"))
    assert df.select(pc)["a"].to_list() == [None]


def test_postcode_takes_the_last_qualifying_group():
    df = pl.DataFrame({"a": ["110001 old 560001", "12345"]})
    _, pc, _ = extract_numbers(pl.col("a"))
    assert df.select(pc)["a"].to_list() == ["560001", "12345"]


def test_number_extraction_on_null_and_empty_addresses():
    df = pl.DataFrame({"a": [None, ""]})
    dg, pc, hn = extract_numbers(pl.col("a"))
    out = df.select(dg.alias("dg"), pc.alias("pc"), hn.alias("hn"))
    assert out["dg"].to_list() == [[], []]
    assert out["pc"].to_list() == [None, None]
    assert out["hn"].to_list() == [None, None]


def test_roman_numerals_and_digits_in_name():
    df = pl.DataFrame({"n": ["phase ii store 7", "ivory tower", "unit xx"]})
    got = df.select(extract_name_numerals(pl.col("n")))["n"].to_list()
    assert sorted(got[0]) == ["7", "ii"]
    assert got[1] == []            # "ivory" must not match "iv"
    assert got[2] == ["xx"]


def test_longer_roman_numeral_wins_over_its_prefix():
    """Alternation is longest-first, so "xviii" is one numeral, not "xvii" plus "i"."""
    got = pl.DataFrame({"n": ["block xviii"]}).select(
        extract_name_numerals(pl.col("n")))["n"].to_list()
    assert got == [["xviii"]]


def test_strip_affixes_removes_longest_tail_repeatedly():
    core, legal = strip_affixes("acme traders pvt ltd", frozenset({"pvt ltd", "ltd"}), frozenset())
    assert core == "acme traders" and legal == "pvt ltd"


def test_strip_affixes_removes_head_once():
    core, legal = strip_affixes("ms acme ltd", frozenset({"ltd"}), frozenset({"ms"}))
    assert core == "acme" and "ms" in legal and "ltd" in legal


def test_name_entirely_legal_suffix_falls_back_to_full_name():
    """Review Focus 4: stripping must never produce an empty core. An empty core would
    match every other empty core, and a false positive costs double."""
    core, legal = strip_affixes("limited", frozenset({"limited"}), frozenset())
    assert core == "limited"
    core2, _ = strip_affixes("sarl", frozenset({"sarl"}), frozenset({"sarl"}))
    assert core2 == "sarl"


def test_strip_affixes_on_empty_name():
    assert strip_affixes("", frozenset({"ltd"}), frozenset()) == ("", "")


def test_strip_affixes_leaves_an_unknown_suffix_alone():
    """A suffix learned from train must not be assumed for an unseen country: anything
    not in the learned set stays part of the core."""
    core, legal = strip_affixes("acme sarl", frozenset({"ltd"}), frozenset())
    assert core == "acme sarl" and legal == ""


def test_abbrev_key_with_a_regex_metacharacter_is_matched_literally():
    """Mapping keys come from YAML. Unescaped, "s.a." would let "." match any character
    and replace text it should not."""
    got = pl.DataFrame({"x": ["acme s.a. ltd", "acme sxay ltd"]}).select(
        normalize_text(pl.col("x")))["x"].to_list()
    assert got == ["acme s a ltd", "acme sxay ltd"]
    got2 = pl.DataFrame({"x": ["acme s.a ltd", "acme sxa ltd"]}).select(
        apply_abbrev(pl.col("x"), {"s.a": "sa"}))["x"].to_list()
    assert got2 == ["acme sa ltd", "acme sxa ltd"]   # "sxa" must not be rewritten
