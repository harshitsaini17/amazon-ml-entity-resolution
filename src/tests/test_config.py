from src.config import load_config

CFG = "configs/default.yaml"


def test_config_exposes_paths_and_stable_hash():
    cfg = load_config(CFG)
    assert cfg.seed == 42
    assert cfg.stage2.k_total == 100
    assert len(cfg.hash) == 12
    assert load_config(CFG).hash == cfg.hash


def test_config_has_no_hardcoded_country_list():
    text = open(CFG).read().lower()
    # Country is an open set: no country may be enumerated as a filter.
    assert "countries:" not in text
    for country in ("us", "india", "france"):
        assert f"- {country}\n" not in text


def test_expected_row_counts_match_measured_dataset():
    cfg = load_config(CFG)
    assert cfg.ingest.expected_rows.train.source1 == 2_206_822
    assert cfg.ingest.expected_rows.test.source3 == 5_082_317


def test_fit_sample_size_is_configured_not_hardcoded():
    assert load_config(CFG).split.fit_sample_size == 400_000
