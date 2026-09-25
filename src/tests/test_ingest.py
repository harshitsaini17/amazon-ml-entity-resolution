"""Ingest robustness. These cover the reader settings that silently corrupt data
if wrong: literal "NA" names, bare quote characters, and ragged rows."""
import polars as pl
import pytest

from src.stage0_ingest import (
    assign_split,
    explode_ground_truth,
    read_source_tsv,
    scan_file_integrity,
)


def _write(tmp_path, name: str, text: str) -> str:
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)


HDR = "entity_id\tbusiness_name\tbusiness_address\tcountry\n"


def test_literal_na_and_none_names_survive_as_strings(tmp_path):
    path = _write(tmp_path, "s1.tsv", HDR +
                  "S1-1\tNA\t1 Main St\tUS\n"
                  "S1-2\tNone\t2 Main St\tUS\n"
                  "S1-3\tnull\t3 Main St\tUS\n"
                  "S1-4\tnan\t4 Main St\tUS\n")
    df = read_source_tsv(path, 1)
    assert df["name_raw"].to_list() == ["NA", "None", "null", "nan"]
    assert df["name_raw"].null_count() == 0


def test_embedded_quote_does_not_shift_columns(tmp_path):
    path = _write(tmp_path, "s2.tsv", HDR +
                  'S2-1\tJoe"s Diner\t5 "A" Block, Sector 2\tIndia\n'
                  "S2-2\tPlain\t6 Main St\tUS\n")
    df = read_source_tsv(path, 2)
    assert df.height == 2
    assert df["name_raw"][0] == 'Joe"s Diner'
    assert df["address_raw"][0] == '5 "A" Block, Sector 2'
    assert df["country_raw"].to_list() == ["India", "US"]


def test_unbalanced_quote_keeps_every_row(tmp_path):
    path = _write(tmp_path, "s2.tsv", HDR +
                  'S2-1\t6" Subs\t1 St\tUS\n'
                  "S2-2\tNext Shop\t2 St\tUS\n"
                  "S2-3\tThird Shop\t3 St\tUS\n")
    df = read_source_tsv(path, 2)
    assert df.height == 3
    assert df["entity_id"].to_list() == ["S2-1", "S2-2", "S2-3"]


def test_empty_field_is_missing_or_empty_string(tmp_path):
    path = _write(tmp_path, "s3.tsv", HDR + "S3-1\tShop\t\tUS\n")
    df = read_source_tsv(path, 3)
    assert df["address_raw"][0] in (None, "")


def test_ids_stay_strings_and_are_not_coerced(tmp_path):
    path = _write(tmp_path, "s1.tsv", HDR + "S1-00123\tShop\t1 St\tUS\n")
    df = read_source_tsv(path, 1)
    assert df["entity_id"][0] == "S1-00123"
    assert df["entity_id"].dtype == pl.String


def test_source_column_comes_from_argument(tmp_path):
    path = _write(tmp_path, "s2.tsv", HDR + "S2-9\tX\t1 St\tUS\n")
    df = read_source_tsv(path, 2)
    assert df["source"].to_list() == [2]
    assert df["source"].dtype == pl.Int8


def test_unexpected_header_is_rejected(tmp_path):
    path = _write(tmp_path, "bad.tsv", "id\tname\taddr\tcountry\nS1-1\tX\t1 St\tUS\n")
    with pytest.raises(ValueError, match="unexpected header"):
        read_source_tsv(path, 1)


def test_integrity_scan_counts_rows_excluding_header(tmp_path):
    path = _write(tmp_path, "g.tsv", HDR + "S1-1\tA\tB\tUS\n" + "S1-2\tC\tD\tUS\n")
    out = scan_file_integrity(path, 4)
    assert out["rows"] == 2 and out["malformed_rows"] == 0


def test_integrity_scan_counts_malformed_rows(tmp_path):
    path = _write(tmp_path, "b.tsv", HDR + "S1-1\tA\tB\tUS\n" + "S1-2\tA\tB\n")
    assert scan_file_integrity(path, 4)["malformed_rows"] == 1


def test_integrity_scan_counts_replacement_chars(tmp_path):
    p = tmp_path / "enc.tsv"
    p.write_bytes(HDR.encode() + b"S1-1\tCaf\xe9\t1 St\tFR\n")   # lone latin-1 byte
    out = scan_file_integrity(str(p), 4)
    assert out["rows"] == 1 and out["replaced_chars"] >= 1


def test_ground_truth_explodes_and_marks_singletons(tmp_path):
    path = _write(tmp_path, "gt.tsv",
                  "source1_entity_id\tmatched_entity_ids\n"
                  "S1-1\tS2-10,S3-20,S3-21\n"
                  "S1-2\t\n")
    links, ents, _ = explode_ground_truth(path)
    assert links.height == 3
    assert sorted(links.filter(pl.col("s1_id") == "S1-1")["match_source"].to_list()) == [2, 3, 3]
    row2 = ents.filter(pl.col("s1_id") == "S1-2").row(0, named=True)
    assert row2["is_singleton"] is True and row2["n_matches"] == 0
    row1 = ents.filter(pl.col("s1_id") == "S1-1").row(0, named=True)
    assert (row1["n_s2"], row1["n_s3"], row1["n_matches"]) == (1, 2, 3)


def test_ground_truth_keeps_every_s1_entity_including_singletons(tmp_path):
    path = _write(tmp_path, "gt.tsv",
                  "source1_entity_id\tmatched_entity_ids\n"
                  "S1-1\t\nS1-2\t\nS1-3\tS2-1\n")
    _, ents, _ = explode_ground_truth(path)
    assert ents.height == 3
    assert int(ents["is_singleton"].sum()) == 2


def test_ground_truth_output_is_sorted_and_deterministic(tmp_path):
    path = _write(tmp_path, "gt.tsv",
                  "source1_entity_id\tmatched_entity_ids\n"
                  "S1-9\tS2-2,S2-1\nS1-1\tS3-1\n")
    a_links, a_ents, a_stats = explode_ground_truth(path)
    b_links, b_ents, b_stats = explode_ground_truth(path)
    assert a_links.equals(b_links) and a_ents.equals(b_ents) and a_stats == b_stats
    assert a_links["s1_id"].to_list() == sorted(a_links["s1_id"].to_list())


def test_split_is_deterministic_md5_bucket():
    ids = pl.DataFrame({"entity_id": [f"S1-{i}" for i in range(2000)]})
    a = assign_split(ids, modulus=100, threshold=10)
    b = assign_split(ids, modulus=100, threshold=10)
    assert a.equals(b)
    share = (a["split"] == "val").mean()
    assert 0.07 < share < 0.13          # ~10%


def test_split_assigns_every_entity_exactly_one_label():
    ids = pl.DataFrame({"entity_id": [f"S1-{i}" for i in range(500)]})
    out = assign_split(ids, modulus=100, threshold=10)
    assert out.height == 500
    assert set(out["split"].unique().to_list()) <= {"val", "fit"}
    assert out["split"].null_count() == 0


def test_duplicate_match_id_within_one_list_is_counted_not_hidden(tmp_path):
    """G0.5 asks for duplicates within a list. De-duplicating silently would hide them."""
    path = _write(tmp_path, "gt.tsv",
                  "source1_entity_id\tmatched_entity_ids\n"
                  "S1-1\tS2-1,S2-1,S3-2\n")
    links, _, stats = explode_ground_truth(path)
    assert stats["raw_link_rows"] == 3
    assert stats["duplicate_in_list"] == 1
    assert links.height == 2


def test_s1_id_used_as_a_match_target_is_counted(tmp_path):
    path = _write(tmp_path, "gt.tsv",
                  "source1_entity_id\tmatched_entity_ids\n"
                  "S1-1\tS2-1,S1-9\n")
    _, _, stats = explode_ground_truth(path)
    assert stats["s1_targets"] == 1
