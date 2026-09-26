from pathlib import Path

import pytest
import yaml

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
    # 0 disables the Phase B fit sample; see the comment in configs/default.yaml. The
    # sampling mechanism is still exercised by
    # test_fit_sample_is_a_stable_subset_when_the_cap_bites, which overrides the value.
    assert load_config(CFG).split.fit_sample_size == 0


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


def test_raw_is_available_on_nested_sections(tmp_path):
    """Regression: `_raw` was set only on the root, so `cfg.stage1.name_abbrev.raw`
    raised AttributeError. Stage 1 needs these as plain dicts, because Polars takes a
    dict and not an attribute namespace."""
    cfg = load_config()
    assert cfg.stage1.name_abbrev.raw == cfg.raw["stage1"]["name_abbrev"]
    assert isinstance(cfg.stage1.suffix.raw, dict)
    assert cfg.stage1.suffix.raw["max_tail_tokens"] == cfg.stage1.suffix.max_tail_tokens


def test_a_reserved_key_nested_in_a_section_is_rejected(tmp_path):
    """A nested `raw` would be shadowed by the accessor: the config would load and
    reading the key would return the property instead of the configured value."""
    base = yaml.safe_load(Path("configs/default.yaml").read_text())
    base["stage1"]["raw"] = {"oops": 1}
    path = tmp_path / "nested_reserved.yaml"
    path.write_text(yaml.safe_dump(base))
    with pytest.raises(ValueError, match=r"stage1\.raw"):
        load_config(path)


def test_override_replaces_an_existing_value_and_changes_the_hash():
    base = load_config(CFG)
    cfg = load_config(CFG, ["stage2.query_cap_per_country=25000"])
    assert cfg.stage2.query_cap_per_country == 25000
    assert cfg.hash != base.hash


def test_override_parses_values_as_yaml():
    cfg = load_config(CFG, ["evaluate.n_debug_rows=7", "evaluate.cap_loss_warn=0.5"])
    assert cfg.evaluate.n_debug_rows == 7 and cfg.evaluate.cap_loss_warn == 0.5


@pytest.mark.parametrize("bad", ["stage2.querry_cap=1", "nosection.key=1", "no_equals_sign",
                                 "seed.child=1"])
def test_override_rejects_unknown_or_malformed_keys(bad):
    with pytest.raises(ValueError):
        load_config(CFG, [bad])


def test_search_hash_ignores_the_query_cap_but_not_search_settings():
    base = load_config(CFG)
    capped = load_config(CFG, ["stage2.query_cap_per_country=25000"])
    assert capped.search_hash == base.search_hash
    assert capped.candidate_hash != base.candidate_hash
    changed = load_config(CFG, ["stage2.k_total=50"])
    assert changed.search_hash != base.search_hash
