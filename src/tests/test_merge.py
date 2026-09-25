"""Merge and cap tests.

The merge decides which pairs Phase A can ever predict, so recall is capped here. Two
properties carry the most weight: provenance must survive the union (a pair found by
two retrievers keeps both ranks), and the cap must never evict a protected pair.
"""
from __future__ import annotations

import polars as pl
import pytest

from src.stage2_merge import CANDIDATE_COLUMNS, combine_cosines, merge_candidates


class C:
    class stage2:
        k_total = 5
        hard_cap = 8
        keep_top_per_retriever = 2
        empty_addr_comb_fallback = "name"


_SCHEMA = {
    "s1_id": pl.String, "cand_id": pl.String, "cand_source": pl.Int8, "country": pl.String,
    "cos_name": pl.Float32, "cos_addr": pl.Float32, "cos_comb": pl.Float32,
    "rank_r1": pl.Int32, "rank_r2": pl.Int32, "rank_r3": pl.Int32,
    "hit_r4": pl.Boolean, "rev_rank": pl.Int32,
}


def _hits(rows) -> pl.DataFrame:
    return pl.DataFrame(rows, schema=_SCHEMA, orient="row")


# --- the four tests the plan specifies -----------------------------------------

def test_union_deduplicates_pairs_found_by_several_retrievers():
    rows = [("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, 1, None, 1, False, None),
            ("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, None, 2, None, False, None)]
    out = merge_candidates(_hits(rows), C)
    assert out.height == 1
    row = out.row(0, named=True)
    assert row["rank_r1"] == 1 and row["rank_r2"] == 2      # provenance merged, not lost


def test_cap_keeps_top_per_retriever_and_every_r4_hit():
    rows = [("S1-1", f"S2-{i}", 2, "us", 0.9 - i / 100, 0.5, 0.9 - i / 100,
             i + 1, None, None, False, None) for i in range(10)]
    rows.append(("S1-1", "S3-99", 3, "us", 0.1, 0.1, 0.1, None, None, None, True, 1))
    out = merge_candidates(_hits(rows), C)
    assert out.height <= C.stage2.hard_cap
    ids = set(out["cand_id"].to_list())
    assert "S3-99" in ids                     # R4 hit survives despite a low cosine
    assert {"S2-0", "S2-1"} <= ids            # top 2 of R1 always kept


def test_final_rank_is_dense_and_ordered_by_cos_comb():
    rows = [("S1-1", "S2-1", 2, "us", 0.5, 0.5, 0.50, 2, None, None, False, None),
            ("S1-1", "S2-2", 2, "us", 0.9, 0.9, 0.90, 1, None, None, False, None)]
    out = merge_candidates(_hits(rows), C).sort("final_rank")
    assert out["cand_id"].to_list() == ["S2-2", "S2-1"]
    assert out["final_rank"].to_list() == [1, 2]


def test_output_is_deterministic():
    rows = [("S1-1", f"S2-{i}", 2, "us", 0.5, 0.5, 0.5, 1, None, None, False, None)
            for i in range(6)]
    assert merge_candidates(_hits(rows), C).equals(merge_candidates(_hits(rows), C))


# --- schema --------------------------------------------------------------------

def test_output_has_exactly_the_frozen_columns():
    """candidates.parquet is a frozen contract: Phase B builds features.parquet keyed on
    it, so a renamed or reordered column is a breaking change."""
    rows = [("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, 1, None, None, False, None)]
    assert merge_candidates(_hits(rows), C).columns == CANDIDATE_COLUMNS


def test_empty_input_yields_an_empty_frame_with_the_right_schema():
    out = merge_candidates(_hits([]), C)
    assert out.height == 0 and out.columns == CANDIDATE_COLUMNS


# --- protection and the cap ----------------------------------------------------

def test_protected_pairs_survive_beyond_k_total():
    """G2.3 allows the maximum to exceed K_total by the R4 hits. Ten R4 hits with
    bottom-of-the-barrel cosines must all survive a k_total of 5."""
    rows = [("S1-1", f"S3-{i}", 3, "us", 0.01, 0.01, 0.01, None, None, None, True, i + 1)
            for i in range(7)]
    out = merge_candidates(_hits(rows), C)
    assert out.height == 7                    # all protected, under hard_cap 8
    assert out["hit_r4"].all()


def test_hard_cap_truncates_even_protected_pairs():
    rows = [("S1-1", f"S3-{i}", 3, "us", i / 100, 0.0, i / 100, None, None, None, True, 1)
            for i in range(20)]
    out = merge_candidates(_hits(rows), C)
    assert out.height == C.stage2.hard_cap
    # Truncation keeps the best cosines, so the highest-scoring R4 hits are the survivors.
    assert out["cand_id"].to_list() == [f"S3-{i}" for i in range(19, 11, -1)]


def test_a_pair_below_keep_top_is_not_protected_by_its_rank():
    """keep_top_per_retriever is 2, so rank 3 earns no protection and must lose to a
    higher cosine."""
    rows = [("S1-1", "S2-low", 2, "us", 0.1, 0.1, 0.10, 3, None, None, False, None)]
    rows += [("S1-1", f"S2-{i}", 2, "us", 0.9, 0.9, 0.90, None, None, i + 1, False, None)
             for i in range(5)]
    out = merge_candidates(_hits(rows), C)
    assert out.height == C.stage2.k_total
    assert "S2-low" not in out["cand_id"].to_list()


def test_each_s1_is_capped_independently():
    rows = []
    for s1 in ("S1-1", "S1-2"):
        rows += [(s1, f"S2-{s1}-{i}", 2, "us", 0.9 - i / 100, 0.5, 0.9 - i / 100,
                  None, None, None, False, None) for i in range(9)]
    out = merge_candidates(_hits(rows), C)
    assert out.group_by("s1_id").len()["len"].to_list() == [C.stage2.k_total] * 2


def test_ties_in_cos_comb_are_broken_by_cand_id():
    """Without a tie-break the cap's choice depends on row order, and re-running the
    merge would emit a different candidate set."""
    rows = [("S1-1", f"S2-{i}", 2, "us", 0.5, 0.5, 0.5, None, None, None, False, None)
            for i in (9, 3, 1, 7, 5, 2, 8)]
    out = merge_candidates(_hits(rows), C).sort("final_rank")
    assert out["cand_id"].to_list() == ["S2-1", "S2-2", "S2-3", "S2-5", "S2-7"]


def test_rank_columns_are_null_when_a_retriever_did_not_return_the_pair():
    rows = [("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, 1, None, None, False, None)]
    row = merge_candidates(_hits(rows), C).row(0, named=True)
    assert row["rank_r1"] == 1
    assert row["rank_r2"] is None and row["rank_r3"] is None
    assert row["hit_r4"] is False and row["rev_rank"] is None


def test_zero_based_ranks_are_rejected():
    """Retrievers emit 1-based ranks. A 0-based part would silently widen protection by
    one candidate per retriever, so it fails loudly instead."""
    rows = [("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, 0, None, None, False, None)]
    with pytest.raises(ValueError, match="1-based"):
        merge_candidates(_hits(rows), C)


# --- cos_comb and the empty-address fallback (user fix #7) ---------------------

def test_cos_comb_is_the_mean_of_the_field_cosines():
    got = combine_cosines(pl.DataFrame({
        "cos_name": pl.Series([0.8], dtype=pl.Float32),
        "cos_addr": pl.Series([0.6], dtype=pl.Float32),
        "addr_empty": [False]}), C)
    assert got.item() == pytest.approx(0.7, abs=1e-6)


def test_cos_comb_falls_back_to_cos_name_when_an_address_is_empty():
    """An empty address zeroes the address block, so a combined cosine could never
    exceed 0.5 and every address-less entity would be penalised. Such pairs use the
    name cosine alone."""
    got = combine_cosines(pl.DataFrame({
        "cos_name": pl.Series([0.8], dtype=pl.Float32),
        "cos_addr": pl.Series([0.0], dtype=pl.Float32),
        "addr_empty": [True]}), C)
    assert got.item() == pytest.approx(0.8, abs=1e-6)


def test_the_fallback_changes_the_ranking_not_just_the_number():
    """The point of fix #7: without it an address-less pair with a perfect name match
    (0.5) sorts below a mediocre pair with both fields (0.6), which is backwards."""
    rows = [("S1-1", "S2-noaddr", 2, "us", 1.0, 0.0, 1.0, None, None, None, False, None),
            ("S1-1", "S2-both", 2, "us", 0.6, 0.6, 0.6, None, None, None, False, None)]
    out = merge_candidates(_hits(rows), C).sort("final_rank")
    assert out["cand_id"].to_list() == ["S2-noaddr", "S2-both"]
