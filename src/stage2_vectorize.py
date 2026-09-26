"""Per-country char-n-gram TF-IDF vector spaces (spec section 9).

One space per country, fitted on S1 + S2 + S3 of that country together, so both sides
of every comparison are expressed in the same basis. Fitting per country rather than
globally is what makes the IDF weights mean something local: "pvt" is near-useless in
India and highly informative in the US, and a single global fit would average that away.

Country is an open set. Nothing here enumerates or validates country strings; a country
seen only in test, or the empty string, gets its own space like any other.

No external data: IDF is estimated from the records being searched, which the spec
permits as unsupervised use of the test records.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import polars as pl
import scipy.sparse as sp
from sklearn.feature_extraction.text import (
    HashingVectorizer,
    TfidfTransformer,
    TfidfVectorizer,
)
from sklearn.preprocessing import normalize

# hstack([sqrt(.5)*name, sqrt(.5)*addr]) makes the dot product of two combined vectors
# equal the mean of the name cosine and the address cosine. See transform_combined.
SQRT_HALF = np.float32(np.sqrt(0.5))

_Fitted = object          # a TfidfVectorizer, or a (HashingVectorizer, TfidfTransformer) pair


def _texts(values: Sequence[str | None]) -> list[str]:
    """Nulls are empty text. An empty address must yield a zero vector, not an error."""
    return ["" if v is None else v for v in values]


def _zero_rows(m: sp.csr_matrix, mask: np.ndarray) -> sp.csr_matrix:
    """Zero out whole rows of a CSR matrix, leaving no explicit zeros behind.

    Preferred over `sp.diags(keep) @ m`: that builds a second matrix and can leave
    explicit zeros in the result, which then inflate nnz through every later matmul.
    `m` is always a matrix we just created, so mutating it is safe.
    """
    if not mask.any():
        return m
    row_of = np.repeat(np.arange(m.shape[0], dtype=np.int64), np.diff(m.indptr))
    m.data[mask[row_of]] = 0
    m.eliminate_zeros()
    return m


@dataclass
class CountryVectorizers:
    """The two fitted spaces for one country, plus which backend each field used."""

    name_vec: _Fitted
    addr_vec: _Fitted
    name_backend: str
    addr_backend: str
    name_features: int
    addr_features: int

    @property
    def backend(self) -> str:
        """"hashing" if either field fell back, so a single flag stays conservative."""
        return "hashing" if "hashing" in (self.name_backend, self.addr_backend) else "tfidf"

    @staticmethod
    def _n_features(vec: _Fitted) -> int:
        """Column count of the space `vec` maps into."""
        if isinstance(vec, tuple):
            return int(vec[0].n_features)
        return len(vec.vocabulary_)

    @staticmethod
    def _tx(vec: _Fitted, texts: Sequence[str | None]) -> sp.csr_matrix:
        """Transform and L2-normalize.

        The tuple check comes first: in the fallback `vec` is a (hashing, tfidf) pair
        and calling `.transform` on it raises AttributeError.
        """
        raw = _texts(texts)
        if not raw:
            # sklearn's transform rejects a zero-row input outright, so the shape has to
            # be built here. This is not a hypothetical: countries are an open set, and
            # a country can hold S1 records with no pool records (or the reverse) in
            # either split. Returning the right *width* is what matters -- the combined
            # space hstacks two of these, and the search transposes one and reads
            # shape[1] to decide there is nothing to search.
            return sp.csr_matrix(
                (0, CountryVectorizers._n_features(vec)), dtype=np.float32)
        if isinstance(vec, tuple):
            hashing, tfidf = vec
            m = tfidf.transform(hashing.transform(raw))
        else:
            m = vec.transform(raw)
        m = m.astype(np.float32, copy=False)
        return normalize(m, norm="l2", copy=False).tocsr()

    def transform_name(self, texts: Sequence[str | None]) -> sp.csr_matrix:
        return self._tx(self.name_vec, texts)

    def transform_addr(self, texts: Sequence[str | None]) -> sp.csr_matrix:
        return self._tx(self.addr_vec, texts)

    def transform_addr_masked(self, texts: Sequence[str | None],
                              empty_addr_mask: Sequence[bool]) -> sp.csr_matrix:
        """Address vectors with masked rows zeroed.

        The one place that decides what "empty address" means as a vector. Both the
        combined space and the merge's row-wise cosines go through it, so a pair's
        cos_addr in candidates.parquet cannot disagree with the cos_addr the search
        ranked it by.
        """
        return _zero_rows(self.transform_addr(texts),
                          np.asarray(empty_addr_mask, dtype=bool))

    def transform_combined(self, names: Sequence[str | None], addrs: Sequence[str | None],
                           empty_addr_mask: Sequence[bool]) -> sp.csr_matrix:
        """Stack the two fields into one space, each scaled by sqrt(0.5).

        For rows i, j with both fields present:
            comb_i . comb_j = 0.5 * cos_name(i,j) + 0.5 * cos_addr(i,j)
        so one top-k search over this space ranks by the mean of the two field
        cosines. That identity is the entire justification for retriever R3.

        A masked (empty) address contributes a zero block, which caps such a row's
        combined cosine at 0.5. Stage 2's merge substitutes cos_name for those pairs
        rather than letting the cap penalise every address-less entity
        (`stage2.empty_addr_comb_fallback`).
        """
        n = self.transform_name(names)
        a = self.transform_addr_masked(addrs, empty_addr_mask)
        return sp.hstack([n * SQRT_HALF, a * SQRT_HALF], format="csr", dtype=np.float32)


def _fit_one(texts: list[str], cfg, analyzer: str,
             ngram_range: tuple[int, int]) -> tuple[_Fitted, str, int]:
    """Fit one field's space, falling back to hashing when TF-IDF will not do.

    Two distinct fallback triggers, both real:
      ValueError  - min_df pruned every term. A country with one record, or a handful
                    of records sharing no n-gram, has no vocabulary at all.
      MemoryError - the vocabulary is larger than we are willing to hold.

    The fallback bounds the *vocabulary*, not the number of non-zeros in any matrix.
    Peak memory during search is controlled by chunking the queries, not by this.
    """
    # Per field: name uses char_wb 3-grams, address uses word tokens. See the comment
    # in configs/default.yaml for the measurement behind the split.
    shared = dict(analyzer=analyzer, ngram_range=tuple(ngram_range), dtype=np.float32)
    try:
        tf = TfidfVectorizer(min_df=cfg.stage2.min_df, sublinear_tf=True, **shared)
        tf.fit(texts)
        if not tf.vocabulary_:
            raise ValueError("empty vocabulary")
        if len(tf.vocabulary_) > cfg.stage2.vocab_max_features:
            raise MemoryError(
                f"vocabulary {len(tf.vocabulary_)} > {cfg.stage2.vocab_max_features}")
        return tf, "tfidf", len(tf.vocabulary_)
    except (ValueError, MemoryError):
        n_features = int(cfg.stage2.hashing_fallback_features)
        hv = HashingVectorizer(n_features=n_features, alternate_sign=False,
                               norm=None, **shared)
        tt = TfidfTransformer(sublinear_tf=True).fit(hv.transform(texts))
        return (hv, tt), "hashing", n_features


def fit_country_vectorizers(names: Sequence[str | None], addrs: Sequence[str | None],
                            cfg) -> CountryVectorizers:
    """Fit both fields for one country. Pass every record of that country, all sources."""
    nv, nb, nf = _fit_one(_texts(names), cfg, cfg.stage2.analyzer,
                          tuple(cfg.stage2.ngram_range))
    av, ab, af = _fit_one(_texts(addrs), cfg, cfg.stage2.addr_analyzer,
                          tuple(cfg.stage2.addr_ngram_range))
    return CountryVectorizers(nv, av, nb, ab, nf, af)


def iter_countries(cfg, split: str) -> list[str]:
    """Every distinct country in `norm.parquet`, sorted, including the empty string.

    Returned as a sorted list rather than a lazy iterator so the per-country loop is
    deterministic and its length is known before the first search starts.
    """
    path = Path(cfg.paths.artifacts) / split / "norm.parquet"
    countries = (pl.scan_parquet(path)
                 .select(pl.col("country").fill_null(""))
                 .unique()
                 .sort("country")
                 .collect(engine="streaming"))
    return countries.get_column("country").to_list()


def backend_summary(vecs: CountryVectorizers) -> dict:
    """The per-country entry the report needs under `stage2.backend_by_country`."""
    return {"name": {"backend": vecs.name_backend, "features": vecs.name_features},
            "addr": {"backend": vecs.addr_backend, "features": vecs.addr_features}}
