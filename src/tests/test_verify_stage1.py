"""Stage 1 gates G1.1-G1.4.

`roc_auc` is the load-bearing computation in G1.3, and G1.3 is the gate that decides
whether normalization helped or hurt, so it is pinned directly rather than only through the
verify. Hard negatives are pinned for the properties the gate depends on: same country, a
shared token, never a true match, and the same set on every run.
"""
from __future__ import annotations

import polars as pl
import pytest

from src.verify.verify_stage1 import (
    build_hard_negatives,
    empty_core_share,
    roc_auc,
    same_country_share,
)


def test_auc_is_one_for_perfect_separation():
    assert roc_auc([90.0, 95.0], [10.0, 20.0]) == 1.0


def test_auc_is_half_for_identical_distributions():
    assert roc_auc([50.0, 50.0], [50.0, 50.0]) == 0.5


def test_auc_is_zero_when_reversed():
    assert roc_auc([10.0], [90.0]) == 0.0


def test_auc_counts_ties_as_half():
    """One positive tied with one negative, one clearly above: 0.5 credit for the tie plus
    1.0 for the win, over 2 comparisons."""
    assert roc_auc([50.0, 90.0], [50.0]) == pytest.approx(0.75)


def test_auc_rejects_an_empty_side():
    """An AUC over no positives is not 0.5, it is undefined. Returning a number here would
    let G1.3 compare two meaningless values and report PASS."""
    with pytest.raises(ValueError, match="at least one"):
        roc_auc([], [1.0])
    with pytest.raises(ValueError, match="at least one"):
        roc_auc([1.0], [])


def _norm(rows):
    return pl.DataFrame(
        rows,
        schema=["entity_id", "source", "country", "name_norm", "name_core"],
        orient="row",
    ).with_columns(pl.col("source").cast(pl.Int8))


NEG_ROWS = [
    ("S1-1", 1, "zedland", "shree ram traders", "shree ram"),
    ("S2-1", 2, "zedland", "shree ram", "shree ram"),          # true match, must be excluded
    ("S2-2", 2, "zedland", "shree kumar", "shree kumar"),      # shares "shree"
    ("S2-3", 2, "zedland", "ram singh", "ram singh"),          # shares "ram"
    ("S3-1", 3, "zedland", "traders united", "traders united"),  # shares "traders"
    ("S3-2", 3, "quixia", "shree ram traders", "shree ram"),   # same tokens, other country
    ("S3-3", 3, "zedland", "alpha beta", "alpha beta"),        # no shared token
]
LINKS = [("S1-1", "S2-1")]


class _Cfg:
    seed = 42

    class verify:
        class stage1:
            n_hard_negatives = 5
            n_auc_entities = 1000
            max_pool_per_token = 200


def _negatives(cfg=_Cfg):
    norm = _norm(NEG_ROWS)
    links = pl.DataFrame(LINKS, schema=["s1_id", "match_id"], orient="row")
    queries = norm.filter(pl.col("entity_id") == "S1-1").select(
        "entity_id", "country", "name_norm"
    )
    return build_hard_negatives(norm.lazy(), links.lazy(), queries.lazy(), cfg).collect()


def test_hard_negatives_share_a_token_and_a_country_but_are_not_true_matches():
    out = _negatives()
    got = set(out["cand_id"].to_list())
    assert got == {"S2-2", "S2-3", "S3-1"}
    assert "S2-1" not in got   # a true match is not a negative
    assert "S3-2" not in got   # right tokens, wrong country
    assert "S3-3" not in got   # same country, no shared token


def test_hard_negatives_never_include_an_s1_record():
    """Negatives come from the S2/S3 pool. An S1 record is a query, never a candidate."""
    assert all(not c.startswith("S1-") for c in _negatives()["cand_id"].to_list())


def test_hard_negatives_are_capped_per_entity_and_deterministic():
    class Capped(_Cfg):
        class verify:
            class stage1:
                n_hard_negatives = 2
                n_auc_entities = 1000
                max_pool_per_token = 200

    first = _negatives(Capped)
    assert first.height == 2
    second = _negatives(Capped)
    assert first["cand_id"].to_list() == second["cand_id"].to_list()


def test_empty_core_share_counts_names_that_are_entirely_droppable():
    """G1.2 asks how often stripping *would* empty the core. The fallback means it never
    does, so the measurable quantity is names whose whole text is a droppable affix."""
    norm = pl.DataFrame({
        "country": ["zedland"] * 4,
        "name_norm": ["pvt ltd", "shree ram pvt ltd", "ltd", "alpha"],
    })
    affixes = pl.DataFrame({
        "country": ["zedland", "zedland"], "affix": ["pvt ltd", "ltd"],
        "position": ["tail", "tail"], "n_tokens": [2, 1], "droppable": [True, True],
    }).with_columns(pl.col("n_tokens").cast(pl.UInt8))
    share, n = empty_core_share(norm.lazy(), affixes)
    assert n == 2                      # "pvt ltd" and "ltd"
    assert share == pytest.approx(0.5)


def test_empty_core_share_ignores_a_non_droppable_affix():
    norm = pl.DataFrame({"country": ["zedland"], "name_norm": ["traders"]})
    affixes = pl.DataFrame({
        "country": ["zedland"], "affix": ["traders"], "position": ["tail"],
        "n_tokens": [1], "droppable": [False],
    }).with_columns(pl.col("n_tokens").cast(pl.UInt8))
    share, n = empty_core_share(norm.lazy(), affixes)
    assert (share, n) == (0.0, 0)


def test_same_country_share_is_measured_over_pairs():
    norm = _norm([
        ("S1-1", 1, "zedland", "a", "a"),
        ("S2-1", 2, "zedland", "a", "a"),
        ("S1-2", 1, "quixia", "b", "b"),
        ("S2-2", 2, "", "b", "b"),          # empty country is a value, not an error
    ])
    links = pl.DataFrame([("S1-1", "S2-1"), ("S1-2", "S2-2")],
                         schema=["s1_id", "match_id"], orient="row")
    share, total, differing = same_country_share(norm.lazy(), links.lazy())
    assert (total, differing) == (2, 1)
    assert share == pytest.approx(0.5)


def test_the_pool_per_token_cap_is_deterministic_when_it_binds():
    """The cap makes the candidate set a subset of the qualifying records, so which subset
    must not vary between runs. `group_by().head()` after a sort is only deterministic if it
    respects input order, which this pins rather than assumes: a cap that shuffled would
    make G1.3's negatives, and so the gate's AUC, different on every run.
    """
    class Capped(_Cfg):
        seed = 42

        class verify:
            class stage1:
                n_hard_negatives = 3
                n_auc_entities = 1000
                max_pool_per_token = 4     # binds: 40 pool records share the token

    rows = [("S1-1", 1, "zedland", "shree ram", "shree ram")]
    rows += [(f"S2-{i}", 2, "zedland", f"shree branch{i}", f"shree branch{i}")
             for i in range(40)]
    norm = _norm(rows)
    # Explicit dtypes: a bare empty frame gets Null columns, which fail the anti-join on
    # a dtype mismatch. Production scans gt_links.parquet, whose columns are String.
    links = pl.DataFrame(schema={"s1_id": pl.String, "match_id": pl.String})
    queries = norm.filter(pl.col("entity_id") == "S1-1").select(
        "entity_id", "country", "name_norm"
    )

    runs = [
        build_hard_negatives(norm.lazy(), links.lazy(), queries.lazy(), Capped)
        .collect()["cand_id"].to_list()
        for _ in range(3)
    ]
    assert len(runs[0]) == 3                 # n_hard_negatives, drawn from the capped set
    assert runs[0] == runs[1] == runs[2], runs


def test_verify_refuses_to_mix_modes(tmp_path, monkeypatch):
    """Verifying full-mode artifacts while reading dev-mode run metrics would report gates
    for a combination that never ran. Caught before any gate is evaluated, because the
    failure found in practice was a FileNotFoundError raised after every gate had been
    computed and then discarded unwritten."""
    from pathlib import Path

    import yaml

    from src.config import load_config
    from src.io_utils import write_parquet
    from src.verify.verify_stage1 import verify

    tree = yaml.safe_load(Path("configs/default.yaml").read_text())
    tree["paths"]["artifacts"] = str(tmp_path / "artifacts")
    tree["paths"]["reports"] = str(tmp_path / "reports")
    cfg_path = tmp_path / "cfg.yaml"
    cfg_path.write_text(yaml.safe_dump(tree))
    cfg = load_config(cfg_path)

    frame = pl.DataFrame({"entity_id": ["S1-1"], "source": [1], "country": ["zedland"],
                          "name_norm": ["a"], "name_core": ["a"]})
    for split in ("train", "test"):
        write_parquet(frame, Path(cfg.paths.artifacts) / split / "norm.parquet",
                      metadata={"mode": "full", "config_hash": cfg.hash})

    with pytest.raises(ValueError, match="mode 'full'.*mode dev was"):
        verify(cfg, "dev")
