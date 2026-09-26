"""Layer evaluator on a hand-built workspace small enough to check by eye."""
from pathlib import Path

import polars as pl
import pytest
import yaml

from src import evaluate_layers as ev
from src.config import load_config


def _norm(rows):
    return pl.DataFrame(rows, schema=["entity_id", "source", "country", "name_core"],
                        orient="row").with_columns(pl.col("source").cast(pl.Int8))


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    tree = yaml.safe_load(Path("configs/default.yaml").read_text())
    tree["paths"]["artifacts"] = str(tmp_path / "artifacts")
    tree["paths"]["output"] = str(tmp_path / "output")
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(tree))
    monkeypatch.chdir(tmp_path)
    conf = load_config(tmp_path / "cfg.yaml")
    tdir = Path(conf.paths.artifacts) / "train"
    tdir.mkdir(parents=True)
    # S1-2's true match sits in another country: the block makes it unreachable.
    _norm([("S1-1", 1, "us", "acme"), ("S1-2", 1, "us", "bolt"), ("S1-3", 1, "india", "")
           , ("S2-1", 2, "us", "acme"), ("S2-2", 2, "france", "bolt"),
           ("S3-1", 3, "india", "x")]).write_parquet(tdir / "norm.parquet")
    pl.DataFrame({"s1_id": ["S1-1", "S1-2"], "match_id": ["S2-1", "S2-2"],
                  "match_source": ["S2", "S2"]}).write_parquet(tdir / "gt_links.parquet")
    for s, ids in ((1, ["S1-1", "S1-2", "S1-3"]), (2, ["S2-1", "S2-2"]), (3, ["S3-1"])):
        pl.DataFrame({"entity_id": ids, "source": [s] * len(ids),
                      "name_raw": [f"n{i}" for i in ids], "address_raw": ["a"] * len(ids),
                      "country_raw": ["c"] * len(ids)}
                     ).with_columns(pl.col("source").cast(pl.Int8)
                                    ).write_parquet(tdir / f"raw_s{s}.parquet")
    return conf


def test_l1_flags_a_true_pair_split_across_countries(cfg):
    rows, m = ev.layer_l1(cfg)
    block = next(r for r in rows if r["gate"].startswith("L1 country block"))
    assert block["status"] == "FAIL"
    assert m["country_block"]["split_across_countries"] == 1
    assert m["country_block"]["same_country_share"] == pytest.approx(0.5)
    debug = pl.read_csv(m["country_block"]["debug"], separator="\t")
    assert debug.get_column("s1_id").to_list() == ["S1-2"]
    assert debug.get_column("match_name").to_list() == ["nS2-2"]


def test_l1_passes_when_every_true_pair_shares_a_country(cfg):
    tdir = Path(cfg.paths.artifacts) / "train"
    pl.DataFrame({"s1_id": ["S1-1"], "match_id": ["S2-1"], "match_source": ["S2"]}
                 ).write_parquet(tdir / "gt_links.parquet")
    rows, m = ev.layer_l1(cfg)
    assert next(r for r in rows if r["gate"].startswith("L1 country block"))["status"] == "PASS"
    assert m["country_block"]["split_across_countries"] == 0


def test_l1_reports_empty_name_core_share(cfg):
    _rows, m = ev.layer_l1(cfg)
    assert m["countries"]["train"]["india"]["empty_core_share"] == 0.5


def test_l0_catches_a_dangling_match_id(cfg):
    tdir = Path(cfg.paths.artifacts) / "train"
    pl.DataFrame({"s1_id": ["S1-1"], "match_id": ["S2-999"], "match_source": ["S2"]}
                 ).write_parquet(tdir / "gt_links.parquet")
    rows, m = ev.layer_l0(cfg)
    assert m["dangling_match_ids"] == 1
    assert next(r for r in rows if "ground truth" in r["gate"])["status"] == "FAIL"


def test_layers_without_inputs_warn_instead_of_passing(cfg):
    for rows, _m in (ev.layer_l3(cfg), ev.layer_l5(cfg), ev.layer_l2(cfg, None)):
        assert [r["status"] for r in rows] == ["WARN"]


def test_evaluate_writes_the_report_and_rejects_unknown_layers(cfg):
    m = ev.evaluate(cfg, ["L1"])
    assert m["n_fail"] == 1
    assert (ev.REPORT_DIR / "layer_gates.md").exists()
    with pytest.raises(ValueError):
        ev.evaluate(cfg, ["L7"])


def _write_tsvs(cfg, match_rows, cand_rows):
    out = Path(cfg.paths.output)
    out.mkdir(parents=True, exist_ok=True)
    (out / "matching_results.tsv").write_text(
        "s1_id\tmatches\n" + "".join(f"{a}\t{b}\n" for a, b in match_rows))
    (out / "candidate_pairs.tsv").write_text(
        "s1_id\tcandidates\n" + "".join(f"{a}\t{b}\n" for a, b in cand_rows))


def test_l5_checks_format_subset_and_coverage(cfg):
    tdir = Path(cfg.paths.artifacts) / "test"
    tdir.mkdir(parents=True)
    _norm([("S1-1", 1, "us", "a"), ("S1-2", 1, "us", "b"), ("S2-1", 2, "us", "a")]
          ).write_parquet(tdir / "norm.parquet")
    _write_tsvs(cfg, [("S1-1", "S2-1"), ("S1-2", "")], [("S1-1", "S2-1"), ("S1-2", "")])
    rows, m = ev.layer_l5(cfg)
    assert m["valid_format"] and m["matches_not_in_candidates"] == 0
    assert m["coverage"]["us"]["with_candidates"] == 1
    # No search parts exist, so the country is reported as not searched.
    assert next(r for r in rows if r["gate"] == "L5 test/us searched")["status"] == "WARN"

    _write_tsvs(cfg, [("S1-1", "S2-1,S3-9")], [("S1-1", "S2-1")])
    rows, m = ev.layer_l5(cfg)
    assert not m["valid_format"]              # S1-2 missing
    assert m["matches_not_in_candidates"] == 1
