"""Address tiers and name commonness.

The tier decides how much Stage 2b trusts an address, so a misclassification changes
which of two candidates wins. No country or language is named here or in the module.
"""
import polars as pl

from src.stage1_address_quality import add_name_freq, assign_tier, content_token_count


class C:
    class stage1:
        landmark_words = ["near", "opp", "behind", "beside", "next", "adjacent",
                          "facing", "front", "pres", "cote", "face", "derriere"]

        class tier:
            vague_max_content_tokens = 3
            clear_min_content_tokens = 3
            clear_min_content_tokens_no_postcode = 5


def _tier(rows):
    df = pl.DataFrame(
        {"address_norm": [r[0] for r in rows],
         "house_number": [r[1] for r in rows],
         "postcode_guess": [r[2] for r in rows],
         "country": [r[3] for r in rows]},
        schema={"address_norm": pl.String, "house_number": pl.String,
                "postcode_guess": pl.String, "country": pl.String},
    )
    return df.select(assign_tier(C).alias("t"))["t"].to_list()


def _content(addr, country):
    df = pl.DataFrame({"address_norm": [addr], "country": [country]})
    return df.select(content_token_count(
        pl.col("address_norm"), C.stage1.landmark_words, pl.col("country")))["address_norm"][0]


def test_empty_address_is_empty_tier():
    assert _tier([("", None, None, "us"), (None, None, None, "us")]) == ["empty", "empty"]


def test_landmark_without_digits_is_vague():
    assert _tier([("near big bazaar mall road", None, None, "india")]) == ["vague"]


def test_few_content_tokens_without_digits_is_vague():
    assert _tier([("mg road", None, None, "india")]) == ["vague"]


def test_house_number_with_postcode_is_clear():
    assert _tier([("12 mg road bengaluru 560001", "12", "560001", "india")]) == ["clear"]


def test_house_number_with_five_content_tokens_and_no_postcode_is_clear():
    assert _tier([("12 rue de la paix centre ville paris", "12", None, "france")]) == ["clear"]


def test_everything_else_is_partial():
    assert _tier([("plot 9 sector 4", "9", None, "india")]) == ["partial"]


def test_country_name_is_not_a_content_token():
    # "france" must not push a thin address over the content-token thresholds.
    assert _tier([("rue france", None, None, "france")]) == ["vague"]


def test_empty_country_does_not_subtract_phantom_tokens():
    r"""With an empty country the pattern becomes \b\b, which matches at every boundary
    in the string, so an unguarded count would subtract more tokens than the address has
    — and "" is an open-set country value the spec requires us to handle."""
    assert _content("12 mg road bengaluru 560001", "") == 5
    assert _tier([("12 mg road bengaluru 560001", "12", "560001", "")]) == ["clear"]


def test_repeated_tokens_are_counted_not_deduplicated():
    """list.set_difference dedupes, counting "mg road road" as 2 tokens. Repetition is
    real content and collapsing it misclassifies addresses in one direction only."""
    assert _content("mg road road", "india") == 3
    assert _tier([("mg road road extension", None, None, "india")]) == ["partial"]


def test_multi_token_country_is_fully_excluded():
    assert _content("rue cote d ivoire", "cote d ivoire") == 1


def test_landmark_matching_is_word_bounded():
    """"nearby" is not a landmark and "frontier" is not "front"."""
    assert _tier([("nearby frontier plaza tower complex", None, None, "us")]) == ["partial"]


def test_digits_alone_prevent_vague():
    """A digit is weak evidence the address locates something, so vague requires none."""
    assert _tier([("near shop 4", None, None, "india")]) == ["partial"]


def test_clear_requires_a_house_number():
    assert _tier([("mg road bengaluru 560001", None, "560001", "india")]) == ["partial"]


def test_name_freq_counts_within_country_and_s1_only():
    df = pl.DataFrame({
        "entity_id": ["S1-1", "S2-1", "S3-1", "S1-2", "S1-3"],
        "source":    [1, 2, 3, 1, 1],
        "country":   ["us", "us", "us", "us", "india"],
        "name_core": ["acme", "acme", "acme", "acme", "acme"]})
    out = add_name_freq(df).sort("entity_id")
    row = out.filter(pl.col("entity_id") == "S1-1").row(0, named=True)
    assert row["name_freq"] == 4        # all sources, us only
    assert row["name_freq_s1"] == 2     # S1-1 and S1-2
    india = out.filter(pl.col("entity_id") == "S1-3").row(0, named=True)
    assert india["name_freq"] == 1


def test_name_freq_s1_is_zero_when_a_name_has_no_s1_record():
    df = pl.DataFrame({
        "entity_id": ["S2-1", "S3-1"], "source": [2, 3],
        "country": ["us", "us"], "name_core": ["orphan", "orphan"]})
    out = add_name_freq(df)
    assert out["name_freq"].to_list() == [2, 2]
    assert out["name_freq_s1"].to_list() == [0, 0]


def test_name_freq_does_not_pool_across_countries():
    df = pl.DataFrame({
        "entity_id": ["S1-1", "S1-2"], "source": [1, 1],
        "country": ["us", "india"], "name_core": ["national", "national"]})
    out = add_name_freq(df)
    assert out["name_freq"].to_list() == [1, 1]
