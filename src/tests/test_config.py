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


def test_config_is_frozen_so_the_hash_cannot_go_stale():
    """cfg.hash is G2.4's value. A config mutated at run time would report a hash that
    no longer describes the config that produced the data."""
    import pytest

    cfg = load_config(CFG)
    with pytest.raises(AttributeError, match="frozen"):
        cfg.stage2.k_total = 999
    assert cfg.stage2.k_total == 100


def test_candidate_hash_ignores_keys_that_do_not_affect_candidates(tmp_path):
    """The workflow is: Stage 2 on train, tune Stage 2b, Stage 2 on test. Editing a
    Stage 2b grid value or a gate threshold in between must not fail G2.4."""
    import yaml

    base = yaml.safe_load(open(CFG))
    a = tmp_path / "a.yaml"
    a.write_text(yaml.safe_dump(base))
    tweaked = yaml.safe_load(open(CFG))
    tweaked["stage2b"]["alpha_values"] = [0.123]
    tweaked["gates"]["g2_2_recall_pass"] = 0.5
    tweaked["paths"]["output"] = "somewhere_else"
    b = tmp_path / "b.yaml"
    b.write_text(yaml.safe_dump(tweaked))

    assert load_config(a).candidate_hash == load_config(b).candidate_hash
    assert load_config(a).full_hash != load_config(b).full_hash


def test_candidate_hash_changes_when_candidate_generation_changes(tmp_path):
    import yaml

    tweaked = yaml.safe_load(open(CFG))
    tweaked["stage2"]["k_name"] = 7
    p = tmp_path / "c.yaml"
    p.write_text(yaml.safe_dump(tweaked))
    assert load_config(p).candidate_hash != load_config(CFG).candidate_hash


def test_empty_config_file_names_the_path(tmp_path):
    import pytest

    p = tmp_path / "empty.yaml"
    p.write_text("# only a comment\n")
    with pytest.raises(ValueError, match="empty.yaml"):
        load_config(p)
