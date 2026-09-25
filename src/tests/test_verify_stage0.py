"""Stage 0 integrity checks (G0.1-G0.5).

The checks run as SQL so the real 12.5M-row files never land in Python memory. These
tests register small frames under the same table names and call the same functions, so
what is tested here is exactly what runs in production.
"""
import polars as pl

from src.verify.verify_stage0 import (
    check_gt_coverage,
    check_gt_targets,
    check_id_integrity,
    check_row_counts,
    connect,
)


def _con(**frames: pl.DataFrame):
    """Register each frame as a table named by its keyword."""
    con = connect(threads=1)
    for name, df in frames.items():
        con.register(name, df)
    return con


def test_detects_duplicate_and_wrong_prefix_ids():
    con = _con(s1=pl.DataFrame({"entity_id": ["S1-1", "S1-1", "S2-3"]}))
    out = check_id_integrity(con, {1: "s1"})
    assert out["duplicate_ids"] == 1
    assert out["wrong_prefix"] == 1


def test_clean_ids_report_zero_violations():
    con = _con(
        s1=pl.DataFrame({"entity_id": ["S1-1", "S1-2"]}),
        s2=pl.DataFrame({"entity_id": ["S2-1"]}),
    )
    out = check_id_integrity(con, {1: "s1", 2: "s2"})
    assert out["duplicate_ids"] == 0
    assert out["wrong_prefix"] == 0
    assert out["cross_file_ids"] == 0
    assert out["total_violations"] == 0


def test_detects_id_present_in_two_files():
    con = _con(
        s2=pl.DataFrame({"entity_id": ["S2-1"]}),
        s3=pl.DataFrame({"entity_id": ["S2-1"]}),
    )
    # The ID is also wrong-prefix for file 3, but cross-file presence is the point here.
    assert check_id_integrity(con, {2: "s2", 3: "s3"})["cross_file_ids"] == 1


def test_gt_coverage_flags_missing_and_duplicated_s1():
    con = _con(
        s1=pl.DataFrame({"entity_id": ["S1-1", "S1-2"]}),
        ents=pl.DataFrame({"s1_id": ["S1-1", "S1-1"]}),
    )
    out = check_gt_coverage(con, "s1", "ents")
    assert out["missing_from_gt"] == 1      # S1-2 never appears
    assert out["duplicated_in_gt"] == 1     # S1-1 appears twice
    assert out["extra_in_gt"] == 0


def test_gt_coverage_flags_gt_rows_with_no_source_record():
    con = _con(
        s1=pl.DataFrame({"entity_id": ["S1-1"]}),
        ents=pl.DataFrame({"s1_id": ["S1-1", "S1-99"]}),
    )
    assert check_gt_coverage(con, "s1", "ents")["extra_in_gt"] == 1


def test_gt_coverage_clean_case():
    con = _con(
        s1=pl.DataFrame({"entity_id": ["S1-1", "S1-2"]}),
        ents=pl.DataFrame({"s1_id": ["S1-1", "S1-2"]}),
    )
    assert check_gt_coverage(con, "s1", "ents")["total_violations"] == 0


def test_gt_targets_flag_unknown_ids_and_s1_targets():
    con = _con(
        links=pl.DataFrame({
            "s1_id": ["S1-1", "S1-1", "S1-2"],
            "match_id": ["S2-1", "S1-9", "S2-404"],
            "match_source": [2, 1, 2],
        }),
        pool=pl.DataFrame({"entity_id": ["S2-1"]}),
    )
    out = check_gt_targets(con, "links", "pool")
    assert out["s1_targets"] == 1          # S1-9 must never be a match target
    assert out["unknown_targets"] == 2     # S1-9 and S2-404 are not in the pool


def test_gt_targets_detect_duplicate_within_one_list():
    con = _con(
        links=pl.DataFrame({
            "s1_id": ["S1-1", "S1-1"],
            "match_id": ["S2-1", "S2-1"],
            "match_source": [2, 2],
        }),
        pool=pl.DataFrame({"entity_id": ["S2-1"]}),
    )
    assert check_gt_targets(con, "links", "pool")["duplicate_in_list"] == 1


def test_gt_targets_take_the_duplicate_count_the_ingest_reported():
    """gt_links.parquet is stored de-duplicated, so SQL over it sees nothing. The count
    the ingest pass collapsed has to survive into the gate, not be rounded away."""
    con = _con(
        links=pl.DataFrame({"s1_id": ["S1-1"], "match_id": ["S2-1"], "match_source": [2]}),
        pool=pl.DataFrame({"entity_id": ["S2-1"]}),
    )
    out = check_gt_targets(con, "links", "pool", reported_duplicates=7)
    assert out["duplicate_in_list_stored"] == 0
    assert out["duplicate_in_list"] == 7
    assert out["total_violations"] == 7


def test_gt_targets_clean_case_passes():
    con = _con(
        links=pl.DataFrame({"s1_id": ["S1-1"], "match_id": ["S2-1"], "match_source": [2]}),
        pool=pl.DataFrame({"entity_id": ["S2-1"]}),
    )
    assert check_gt_targets(con, "links", "pool")["total_violations"] == 0


def test_row_counts_allow_the_header_row_difference():
    # The spec's published figures count the header line; data rows are one fewer.
    # G0.1's pass condition is "within 1 of expected".
    ok, diff = check_row_counts(measured=2_206_821, expected=2_206_822, tolerance=1)
    assert ok is True and diff == -1


def test_row_counts_reject_a_real_shortfall():
    ok, diff = check_row_counts(measured=2_200_000, expected=2_206_822, tolerance=1)
    assert ok is False and diff == -6822
