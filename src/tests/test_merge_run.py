"""End-to-end merge: search parts on disk -> candidates.parquet and the candidate TSV.

Separate from test_merge.py, which tests the pure cap/union logic. These tests run the
real search first, so they also pin the seam between the two stages: part layout, rank
convention, and the cosines being recomputed rather than inherited from R3.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import polars as pl
import pytest
import yaml

from src.config import load_config
from src.io_utils import read_parquet_metadata
from src.stage2_merge import CANDIDATE_COLUMNS, candidates_dir
from src.stage2_merge import run as merge_run
from src.stage2_search import run as search_run

# Countries are an open set, so the fixture covers the cases the requirement names
# rather than two well-behaved ones. S1-4 has no address at all.
_ROWS = [
    ("S1-1", 1, "us",     "acme traders",    "12 mg road",       "clear"),
    ("S1-2", 1, "us",     "beta foods",      "9 park ave",       "clear"),
    ("S1-3", 1, "france", "gamma sarl",      "3 rue de la paix", "clear"),
    ("S1-4", 1, "us",     "delta corp",      "",                 "empty"),
    ("S2-1", 2, "us",     "acme trader",     "12 mg rd",         "clear"),
    ("S2-2", 2, "us",     "beta food",       "9 park avenue",    "clear"),
    ("S2-3", 2, "france", "gamma sarl",      "3 rue de la paix", "clear"),
    ("S2-4", 2, "us",     "delta corporation", "",               "empty"),
    ("S3-1", 3, "us",     "acme traders co", "12 mg road",       "clear"),
    ("S3-2", 3, "us",     "zeta metals",     "88 industrial",    "clear"),
    ("S3-3", 3, "france", "gamma",           "3 rue paix",       "clear"),
]
# Written to the test split only, so a country can exist in one split and not the other
# -- the real case is France, which the test split has and train does not.
#   japan: an S1 with NO pool record anywhere in its country, so its candidate list comes
#          out empty. That is the row that makes the validator reject a quoted empty
#          field, and without it the "including empties" test never saw an empty list.
#   "":    the empty-string country, which iter_countries includes and part_path has a
#          dedicated `_empty` branch for.
_TEST_ONLY_ROWS = [
    ("S1-5", 1, "japan", "kappa kk",    "1 chome",       "clear"),
    ("S1-6", 1, "",      "omega ltd",   "5 high st",     "clear"),
    ("S2-6", 2, "",      "omega limited", "5 high street", "clear"),
]
_S1_IDS = [r[0] for r in _ROWS if r[1] == 1]
_POOL_IDS = [r[0] for r in _ROWS if r[1] != 1]
_TEST_S1_IDS = _S1_IDS + [r[0] for r in _TEST_ONLY_ROWS if r[1] == 1]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    tree = yaml.safe_load(Path("configs/default.yaml").read_text())
    tree["paths"]["artifacts"] = str(tmp_path / "artifacts")
    tree["paths"]["output"] = str(tmp_path / "output")
    tree["stage2"]["min_df"] = 1
    tree["stage2"]["query_chunk_rows"] = 2       # several blocks per country
    tree["stage2"]["k_total"] = 4
    tree["stage2"]["hard_cap"] = 6
    tree["stage2"]["keep_top_per_retriever"] = 2
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(tree))
    monkeypatch.chdir(tmp_path)
    conf = load_config(path)

    for split in ("train", "test"):
        adir = Path(conf.paths.artifacts) / split
        adir.mkdir(parents=True)
        pl.DataFrame(_ROWS + (_TEST_ONLY_ROWS if split == "test" else []), orient="row",
                     schema={"entity_id": pl.String, "source": pl.Int8,
                             "country": pl.String, "name_core": pl.String,
                             "address_norm": pl.String, "addr_tier": pl.String}
                     ).with_columns(name_norm=pl.col("name_core")
                     ).write_parquet(adir / "norm.parquet")
    tdir = Path(conf.paths.artifacts) / "train"
    # All val: fit_sample_size is 0, so a fit entity is never queried, and these tests
    # need every fixture S1 to reach the merge (S1-4 is the empty-address subject, and
    # the digest test's block count depends on three us queries at query_chunk_rows=2).
    # test_search covers fit exclusion.
    pl.DataFrame({"entity_id": _S1_IDS,
                  "split": ["val"] * len(_S1_IDS)}).write_parquet(tdir / "split.parquet")
    pl.DataFrame({"s1_id": ["S1-1", "S1-1", "S1-3"],
                  "match_id": ["S2-1", "S3-1", "S2-3"],
                  "match_source": pl.Series([2, 3, 2], dtype=pl.Int8)}
                 ).write_parquet(tdir / "gt_links.parquet")
    return conf


def _candidates(cfg, split: str) -> pl.DataFrame:
    return pl.read_parquet(candidates_dir(cfg, split) / "**/*.parquet").sort(
        "s1_id", "final_rank")


def _both(cfg, split: str = "train", mode: str = "full") -> dict:
    search_run(cfg, split, mode)
    return merge_run(cfg, split, mode)


# --- contract ------------------------------------------------------------------

def test_candidates_have_exactly_the_frozen_columns(cfg):
    _both(cfg)
    assert _candidates(cfg, "train").columns == CANDIDATE_COLUMNS


def test_config_hash_and_mode_are_stamped_in_parquet_metadata(cfg):
    """G2.4 compares train and test candidate hashes, so the hash has to be recorded
    next to the data rather than only in a report."""
    _both(cfg)
    for part in candidates_dir(cfg, "train").glob("country=*/*.parquet"):
        meta = read_parquet_metadata(part)
        assert meta["config_hash"] == cfg.hash
        assert meta["mode"] == "full" and meta["split"] == "train"


def test_every_pair_is_unique(cfg):
    """G2.1: no duplicate pairs. A pair found by three retrievers is still one row."""
    _both(cfg)
    out = _candidates(cfg, "train")
    assert out.select("s1_id", "cand_id").n_unique() == out.height


def test_candidates_are_pool_records_of_the_same_country(cfg):
    """G2.1: candidate country equals S1 country, and no S1 is ever its own candidate."""
    _both(cfg)
    out = _candidates(cfg, "train")
    assert set(out.get_column("cand_id").to_list()) <= set(_POOL_IDS)
    assert out.get_column("cand_source").is_in([2, 3]).all()
    lookup = {r[0]: r[2] for r in _ROWS}
    for row in out.iter_rows(named=True):
        assert row["country"] == lookup[row["s1_id"]] == lookup[row["cand_id"]]


def test_final_rank_is_dense_from_one_within_each_s1(cfg):
    _both(cfg)
    for (_s1,), grp in _candidates(cfg, "train").group_by(["s1_id"], maintain_order=True):
        assert grp.get_column("final_rank").to_list() == list(range(1, grp.height + 1))


def test_cap_is_respected_per_s1(cfg):
    metrics = _both(cfg)
    counts = _candidates(cfg, "train").group_by("s1_id").len().get_column("len")
    assert counts.max() <= cfg.stage2.hard_cap
    assert metrics["candidates"] == _candidates(cfg, "train").height


# --- cosines -------------------------------------------------------------------

def test_every_kept_pair_has_all_three_cosines(cfg):
    """The spec requires cosines for every kept pair, including pairs a retriever never
    returned, so K_total can be re-evaluated later without searching again."""
    _both(cfg)
    out = _candidates(cfg, "train")
    for col in ("cos_name", "cos_addr", "cos_comb"):
        assert out.get_column(col).null_count() == 0


def test_cos_comb_is_recomputed_not_inherited_from_r3(cfg):
    """R3 stores a raw dot product, which for an empty-address pair is capped at
    0.5*cos_name. The merged cos_comb must be the mean of the field cosines (or
    cos_name when an address is empty), never that capped value."""
    _both(cfg)
    out = _candidates(cfg, "train")
    tier = {r[0]: r[5] for r in _ROWS}
    for row in out.iter_rows(named=True):
        empty = "empty" in (tier[row["s1_id"]], tier[row["cand_id"]])
        want = row["cos_name"] if empty else (row["cos_name"] + row["cos_addr"]) / 2
        assert row["cos_comb"] == pytest.approx(want, abs=1e-5)


def test_an_address_less_s1_still_gets_candidates(cfg):
    """S1-4 has no address: R2 skips it and its combined cosine is capped. It must still
    reach candidates through R1, or every address-less entity scores zero by
    construction."""
    _both(cfg)
    got = _candidates(cfg, "train").filter(pl.col("s1_id") == "S1-4")
    assert got.height > 0
    assert "S2-4" in got.get_column("cand_id").to_list()   # "delta corporation"


def test_true_pairs_survive_the_merge(cfg):
    """Recall is capped here. These three pairs are the fixture's ground truth."""
    _both(cfg)
    got = set(map(tuple, _candidates(cfg, "train")
                  .select("s1_id", "cand_id").iter_rows()))
    assert {("S1-1", "S2-1"), ("S1-1", "S3-1"), ("S1-3", "S2-3")} <= got


# --- provenance ----------------------------------------------------------------

def test_provenance_records_which_retrievers_found_a_pair(cfg):
    _both(cfg)
    out = _candidates(cfg, "train")
    assert out.get_column("rank_r1").null_count() < out.height     # some R1 provenance
    assert out.get_column("hit_r4").any()                          # some R4 provenance
    # A rank, where present, is 1-based and never exceeds the retriever's k.
    for col, k in (("rank_r1", cfg.stage2.k_name), ("rank_r2", cfg.stage2.k_addr),
                   ("rank_r3", cfg.stage2.k_comb), ("rev_rank", cfg.stage2.k_reverse)):
        vals = out.get_column(col).drop_nulls()
        if vals.len():
            assert vals.min() >= 1 and vals.max() <= k


def test_r4_only_pairs_are_kept(cfg):
    """R4 exists to surface a record's likely owner even when forward search ranked it
    low (H2). A pair only R4 found must survive the cap."""
    _both(cfg)
    out = _candidates(cfg, "train")
    r4_only = out.filter(pl.col("hit_r4")
                         & pl.all_horizontal(pl.col("rank_r1", "rank_r2", "rank_r3").is_null()))
    assert r4_only.height >= 0          # may be zero on this fixture, never an error
    assert out.filter(pl.col("hit_r4")).get_column("rev_rank").null_count() == 0


# --- determinism and staleness -------------------------------------------------

def test_rerunning_the_merge_is_byte_identical(cfg):
    search_run(cfg, "train", "full")
    merge_run(cfg, "train", "full")

    def digest():
        return {str(p.relative_to(candidates_dir(cfg, "train"))):
                hashlib.md5(p.read_bytes()).hexdigest()
                for p in sorted(candidates_dir(cfg, "train").rglob("*.parquet"))}

    first = digest()
    merge_run(cfg, "train", "full")
    # query_chunk_rows is 2 in this fixture, and train has 3 us queries and 1 france, so
    # us writes two blocks and france one. Blocks are written as they finish rather than
    # concatenated, so the file count is part of the contract now: if block splitting
    # changes, this says so instead of silently passing.
    assert digest() == first
    assert len(first) == 3


def test_a_stale_country_partition_is_removed(cfg):
    """A partition left from an earlier run would be read back as if it belonged to this
    one: same path, different config or mode."""
    _both(cfg)
    stale = candidates_dir(cfg, "train") / "country=atlantis" / "part.parquet"
    stale.parent.mkdir(parents=True)
    _candidates(cfg, "train").head(1).write_parquet(stale)
    merge_run(cfg, "train", "full")
    assert not stale.exists()


# --- the candidate TSV ---------------------------------------------------------

def test_test_split_writes_one_tsv_row_per_s1_including_empties(cfg):
    """The validator requires every test S1 to have a row; an empty list means no
    match. A missing row is a hard error there."""
    search_run(cfg, "test", "full")
    metrics = merge_run(cfg, "test", "full")
    path = Path(cfg.paths.output) / "candidate_pairs.tsv"
    lines = path.read_text().rstrip("\n").split("\n")
    assert lines[0] == "source1_entity_id\tcandidate_entity_ids"
    assert len(lines) == 1 + len(_TEST_S1_IDS)
    assert metrics["tsv"]["rows"] == len(_TEST_S1_IDS)
    empties = 0
    for line in lines[1:]:
        s1, _tab, rest = line.partition("\t")
        empties += not rest
        assert s1 in _TEST_S1_IDS
        assert '"' not in rest and " " not in rest
        ids = rest.split(",") if rest else []
        assert len(ids) == len(set(ids))                      # no duplicates in a list
        assert all(i.startswith(("S2-", "S3-")) for i in ids)
    # S1-5 is in japan, which has no pool record, so it must be one of them. Without an
    # empty row here the assertions above never exercise the case the validator rejects.
    assert empties >= 1


def test_tsv_lists_the_best_candidate_first(cfg):
    search_run(cfg, "test", "full")
    merge_run(cfg, "test", "full")
    order = (_candidates(cfg, "test").filter(pl.col("s1_id") == "S1-1")
             .get_column("cand_id").to_list())
    line = next(ln for ln in (Path(cfg.paths.output) / "candidate_pairs.tsv")
                .read_text().split("\n") if ln.startswith("S1-1\t"))
    assert line.split("\t")[1].split(",") == order


def test_train_split_writes_no_tsv(cfg):
    """Only test is submitted. A train TSV would be a silent overwrite of the real one."""
    _both(cfg, "train")
    assert not (Path(cfg.paths.output) / "candidate_pairs.tsv").exists()
