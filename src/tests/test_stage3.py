import numpy as np
import polars as pl

from src.stage3_model import FEATURES, _half, build_features, derive_text


def _text() -> pl.DataFrame:
    return derive_text(pl.DataFrame({
        "entity_id": ["S1-1", "S2-1", "S3-1"],
        "country": ["india", "india", "india"],
        "name_norm": ["acme steel pvt ltd", "acme steel private limited", "zeta foods"],
        "name_core": ["acme steel", "acme steel", "zeta foods"],
        "name_legal": ["pvt ltd", "pvt ltd", None],
        "address_norm": ["12 mg road pune", "12 m g road pune", ""],
        "postcode_guess": ["411001", "411001", None],
        "house_number": ["12", "12", None],
        "addr_tier": ["clear", "clear", "empty"],
        "name_freq": [3, 3, 1],
        "digit_groups": [["12", "411001"], ["12", "411001"], []],
        "name_numerals": [[], [], []],
    }, schema_overrides={"name_freq": pl.UInt32}))


def _cands() -> pl.DataFrame:
    return pl.DataFrame({
        "s1_id": ["S1-1", "S1-1"], "cand_id": ["S2-1", "S3-1"],
        "cand_source": [2, 3], "country": ["india", "india"],
        "cos_name": [0.9, 0.1], "cos_addr": [0.8, 0.0], "cos_comb": [0.85, 0.05],
        "rank_r1": [1, 2], "rank_r2": [1, None], "rank_r3": [None, None],
        "hit_r4": [True, False], "rev_rank": [1, None], "final_rank": [1, 2],
    }, schema_overrides={"cand_source": pl.Int8, "cos_name": pl.Float32,
                         "cos_addr": pl.Float32, "cos_comb": pl.Float32,
                         "rank_r1": pl.Int32, "rank_r2": pl.Int32, "rank_r3": pl.Int32,
                         "rev_rank": pl.Int32, "final_rank": pl.Int32})


def test_features_have_every_column_and_no_nulls():
    f = build_features(_cands(), _text())
    assert f.columns == ["s1_id", "cand_id", *FEATURES]
    assert f.height == 2
    assert f.select(FEATURES).null_count().sum_horizontal().item() == 0


def test_true_pair_scores_higher_than_unrelated_pair_on_string_features():
    f = build_features(_cands(), _text()).sort("cand_id")
    good, bad = f.row(0, named=True), f.row(1, named=True)
    for col in ("name_tsr", "core_tsr", "addr_tsr", "digits_jacc"):
        assert good[col] > bad[col], col
    assert good["pc_eq"] == 1 and bad["pc_eq"] == 0
    assert good["cos_gap_top"] == 0.0 and bad["cos_gap_top"] > 0


def test_missing_text_side_is_filled_not_dropped():
    c = _cands().head(1).with_columns(pl.lit("S9-404").alias("cand_id"))
    f = build_features(c, _text())
    assert f.height == 1 and f.select(FEATURES).null_count().sum_horizontal().item() == 0


def test_half_split_is_deterministic_and_roughly_balanced():
    ids = pl.Series([f"S1-{i}" for i in range(2000)])
    a, b = _half(ids, 7), _half(ids, 7)
    assert np.array_equal(a, b)
    assert 0.4 < a.mean() < 0.6


def _pair(name_a, addr_a, name_b, addr_b):
    """Features of one S1-1/S2-1 pair with the given text (other columns neutral)."""
    t = _text().head(2).with_columns(pl.Series("name_norm", [name_a, name_b]),
                                     pl.Series("name_core", [name_a, name_b]),
                                     pl.Series("address_norm", [addr_a, addr_b]))
    t = derive_text(t.drop("sk", "skc", "nonlatin", "askel", "nums", "name_toks",
                           "addr_toks"))
    return build_features(_cands().head(1), t).row(0, named=True)


def test_indic_script_name_matches_its_latin_form_on_skeleton_features():
    same = _pair("shiva services private limited", "", "शिवा सर्विसेज प्राइवेट लिमिटेड", "")
    other = _pair("shiva services private limited", "", "गणेश फूड्स प्राइवेट लिमिटेड", "")
    assert same["name_tsr"] < 0.5                  # the raw string features are blind
    assert same["sk_tsr"] > 0.9 > other["sk_tsr"]
    assert same["script_mix"] == 1


def test_conflicting_address_number_is_counted():
    same = _pair("kgs india", "20 b abdul hamid st kolkata", "kgs india", "0020 b abdul hamid st kolkata")
    diff = _pair("kgs india", "20 b abdul hamid st kolkata", "kgs india", "31 b abdul hamid st kolkata")
    assert same["num_conflict"] == 0 and same["num_first_eq"] == 1
    assert diff["num_conflict"] == 1 and diff["num_first_eq"] == 0


def test_unmatched_distinctive_token_is_flagged():
    f = _pair("jaipur media", "", "jaipur grenden", "")
    assert f["unm_n_a"] == 1 and f["unm_n_b"] == 1 and f["unm_idf_a"] > 0
    typo = _pair("aradhya infratech", "", "aradhya infatech", "")
    assert typo["unm_n_a"] == 0 and typo["idf_jacc"] == 1.0


def test_streamed_corpus_idf_equals_in_memory_idf(tmp_path, monkeypatch):
    import types

    import src.stage3_model as m
    text = _text()
    (tmp_path / "train").mkdir()
    text.select("entity_id", "country", *m.TEXT_COLS).write_parquet(tmp_path / "train" / "norm.parquet")
    cfg = types.SimpleNamespace(paths=types.SimpleNamespace(artifacts=str(tmp_path)))
    monkeypatch.setattr(m, "DERIVE_CHUNK_ROWS", 1)      # one record per worker chunk
    streamed = m.corpus_idf(cfg, "train")
    assert streamed["name"] == m.token_idf(text, "name_toks")
    assert streamed["addr"] == m.token_idf(text, "addr_toks")
