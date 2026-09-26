"""Stage 2 vectorizer tests.

The load-bearing property is the one in
`test_combined_dot_product_equals_mean_of_field_cosines`: the whole reason R3 exists
is that a single top-k search over the combined space is algebraically the same as
ranking by the mean of the two field cosines. If that identity breaks, R3 is
silently searching a space nobody reasoned about.
"""
from __future__ import annotations

import numpy as np
import polars as pl
import pytest
import scipy.sparse as sp

from src.stage2_vectorize import fit_country_vectorizers, iter_countries


class C:
    class stage2:
        ngram_range = [3, 3]
        analyzer = "char_wb"
        # Address uses word tokens in production, so the stub does too: these tests
        # should exercise the representation that ships.
        addr_analyzer = "word"
        addr_ngram_range = [1, 1]
        min_df = 2
        hashing_fallback_features = 4096
        vocab_max_features = 1_000_000

    class paths:
        artifacts = None          # set per-test when iter_countries is exercised


NAMES = ["acme traders", "acme trader", "beta foods", "gamma shop", "acme traders"]
ADDRS = ["12 mg road", "12 mg rd", "9 park ave", "", "12 mg road"]


def _row_norms(m: sp.csr_matrix) -> np.ndarray:
    return np.sqrt(np.asarray(m.multiply(m).sum(axis=1))).ravel()


def test_combined_dot_product_equals_mean_of_field_cosines():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    mask = [not a for a in ADDRS]
    comb = v.transform_combined(NAMES, ADDRS, mask)
    n = v.transform_name(NAMES)
    a = v.transform_addr(ADDRS)
    got = (comb[0] @ comb[1].T).toarray()[0, 0]
    want = 0.5 * (n[0] @ n[1].T).toarray()[0, 0] + 0.5 * (a[0] @ a[1].T).toarray()[0, 0]
    assert got == pytest.approx(want, abs=1e-6)


def test_empty_address_gets_a_zero_vector():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    a = v.transform_addr(ADDRS)
    assert a[3].nnz == 0            # ADDRS[3] is ""


def test_matrices_are_float32_and_l2_normalised():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    n = v.transform_name(NAMES)
    assert n.dtype == np.float32
    norms = _row_norms(n)
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-5)


def test_hashing_fallback_when_vocabulary_too_large():
    class Small(C):
        class stage2(C.stage2):
            vocab_max_features = 1      # force the fallback

    v = fit_country_vectorizers(NAMES, ADDRS, Small)
    assert v.backend == "hashing"
    assert v.transform_name(NAMES).dtype == np.float32


def test_single_record_country_does_not_crash():
    # min_df=2 can empty the vocabulary; a one-record country must still vectorize.
    v = fit_country_vectorizers(["solo shop"], ["1 st"], C)
    assert v.transform_combined(["solo shop"], ["1 st"], [False]).shape[0] == 1


# --- regression tests for the fallback path (user bug fix #5) -------------------

def test_fallback_transform_does_not_call_transform_on_the_tuple():
    """`name_vec` is a (hashing, tfidf) pair in the fallback. Dispatching on the
    tuple has to happen before any .transform call, or every fallback country dies
    with AttributeError: 'tuple' object has no attribute 'transform'."""
    class Small(C):
        # 1, not a larger number: address uses word tokens and its vocabulary here is 3
        # terms, so a threshold of 5 sent only `name` down the fallback path and this
        # test quietly stopped covering `addr`. Any vocabulary of 2+ terms exceeds 1.
        class stage2(C.stage2):
            vocab_max_features = 1

    v = fit_country_vectorizers(NAMES, ADDRS, Small)
    assert isinstance(v.name_vec, tuple) and isinstance(v.addr_vec, tuple)
    for m in (v.transform_name(NAMES), v.transform_addr(ADDRS)):
        assert m.dtype == np.float32
        norms = _row_norms(m)
        assert np.allclose(norms[norms > 0], 1.0, atol=1e-5)


def test_fallback_width_is_the_configured_feature_count():
    class Small(C):
        class stage2(C.stage2):
            vocab_max_features = 1
            hashing_fallback_features = 1024

    v = fit_country_vectorizers(NAMES, ADDRS, Small)
    assert v.transform_name(NAMES).shape[1] == 1024
    assert v.transform_addr(ADDRS).shape[1] == 1024      # both fields, not just name


def test_combined_identity_holds_in_the_fallback_too():
    class Small(C):
        class stage2(C.stage2):
            vocab_max_features = 1

    v = fit_country_vectorizers(NAMES, ADDRS, Small)
    comb = v.transform_combined(NAMES, ADDRS, [not a for a in ADDRS])
    n, a = v.transform_name(NAMES), v.transform_addr(ADDRS)
    got = (comb[0] @ comb[1].T).toarray()[0, 0]
    want = 0.5 * (n[0] @ n[1].T).toarray()[0, 0] + 0.5 * (a[0] @ a[1].T).toarray()[0, 0]
    assert got == pytest.approx(want, abs=1e-6)


def test_per_field_backends_are_recorded_separately():
    """The report wants backend per country *and field*; `backend` alone cannot say
    which field fell back."""
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    assert (v.name_backend, v.addr_backend, v.backend) == ("tfidf", "tfidf", "tfidf")

    solo = fit_country_vectorizers(["solo shop"], ["1 st"], C)
    assert solo.name_backend == "hashing" and solo.backend == "hashing"


# --- masking and nulls ---------------------------------------------------------

def test_mask_zeroes_the_address_block_of_masked_rows_only():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    width = v.transform_name(NAMES).shape[1]
    mask = [False, True, False, True, False]
    comb = v.transform_combined(NAMES, ADDRS, mask)
    addr_block = comb[:, width:]
    for i, masked in enumerate(mask):
        if masked:
            assert addr_block[i].nnz == 0, f"row {i} should have no address block"
    assert addr_block[0].nnz > 0        # row 0 is unmasked and has an address


def test_null_address_is_treated_as_empty():
    addrs = ["12 mg road", None, "9 park ave", "", "12 mg road"]
    v = fit_country_vectorizers(NAMES, addrs, C)
    a = v.transform_addr(addrs)
    assert a[1].nnz == 0 and a[3].nnz == 0


def test_combined_norm_is_one_with_both_fields_and_sqrt_half_with_one():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    # Mask row 1's address. Rows 0 and 1 both have in-vocabulary names and addresses,
    # so this isolates the effect of the mask itself.
    comb = v.transform_combined(NAMES, ADDRS, [False, True, False, False, False])
    norms = _row_norms(comb)
    # sqrt(0.5)^2 + sqrt(0.5)^2 = 1 when neither block is empty.
    assert norms[0] == pytest.approx(1.0, abs=1e-5)
    # A zeroed address block leaves only sqrt(0.5) of the norm, which is exactly why a
    # combined cosine cannot exceed 0.5 for such a record (see user fix #7).
    assert norms[1] == pytest.approx(np.sqrt(0.5), abs=1e-5)


def test_a_name_with_no_surviving_ngram_gets_a_zero_vector():
    """min_df prunes n-grams seen in fewer than min_df records, so a name sharing no
    n-gram with any other record in its country vectorizes to all zeros and is
    unreachable by cosine search at any threshold. Such records depend entirely on the
    exact-key retrievers; the count belongs in the Stage 2 report as a recall ceiling."""
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    n = v.transform_name(NAMES)
    assert n[3].nnz == 0                     # "gamma shop": no shared 3-gram
    assert n[0].nnz > 0                      # "acme traders": shares with "acme trader"
    comb = v.transform_combined(NAMES, ADDRS, [not a for a in ADDRS])
    assert comb[3].nnz == 0                  # zero name and masked address -> unreachable


# --- iter_countries ------------------------------------------------------------

def test_iter_countries_is_sorted_and_distinct(tmp_path):
    adir = tmp_path / "train"
    adir.mkdir()
    pl.DataFrame({"entity_id": ["a", "b", "c", "d"],
                  "country": ["us", "india", "us", ""]}).write_parquet(adir / "norm.parquet")

    class Cfg(C):
        class paths:
            artifacts = str(tmp_path)

    assert iter_countries(Cfg, "train") == ["", "india", "us"]


def test_transforming_no_rows_returns_an_empty_matrix_of_the_right_width():
    """A country can have S1 records and no pool records, or the reverse, because the
    country set is open. sklearn's transform raises on a zero-row input, so without this
    the whole search stage dies on such a country rather than returning no candidates.
    The width has to be right: the combined space hstacks two of these, and the search
    reads the transposed pool's shape[1] to decide there is nothing to search.
    """
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    n, a = v.transform_name([]), v.transform_addr([])
    assert n.shape == (0, v.name_features) and n.nnz == 0
    assert a.shape == (0, v.addr_features) and a.nnz == 0
    comb = v.transform_combined([], [], [])
    assert comb.shape == (0, v.name_features + v.addr_features)
    # The transpose the search actually performs must report zero searchable columns.
    assert comb.T.tocsr().shape == (v.name_features + v.addr_features, 0)
