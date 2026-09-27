"""Stage 3: a learned pair classifier over Stage 2 candidates, then a tuned decision.

Stage 2b scores a pair with one number (cosine or a fuzzy ratio) and thresholds it.
On train/India that reaches macro F0.5 0.60, while a perfect decision over the same
candidates reaches 0.97: the loss is in the decision, not the retrieval. A gradient
boosted classifier over ~25 pair features closes most of that gap.

Train: features for every candidate of the searched val entities, split into two
halves by a seeded hash of s1_id. The model fits on half A; the decision rule (D1/D2/D3
from Stage 2b) is tuned on half B's out-of-sample probabilities and that score is what
gets reported. The model is then refit on both halves at the same iteration count and
saved, together with the tuned rule, for test.

Test: score every candidate part, apply the saved rule, write the submission.

scikit-learn's HistGradientBoostingClassifier stands in for LightGBM: same family of
model, already installed, and no new dependency two days before the deadline.
"""
from __future__ import annotations

import gc
import json
import multiprocessing
import os
import re
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import polars as pl
from rapidfuzz import fuzz, process
from sklearn.ensemble import HistGradientBoostingClassifier

from src.io_utils import step, write_json, write_parquet
from src.metrics import f05_breakdown, macro_f05
from src.stage2b_baseline import (_all_s1, _apply_best, _part_files, tune,
                                  write_submission)
from src.translit import skeleton, transliterate

TEXT_COLS = ("name_norm", "name_core", "name_legal", "address_norm", "postcode_guess",
             "house_number", "addr_tier", "name_freq", "digit_groups", "name_numerals")
TIERS = {"empty": 0, "vague": 1, "partial": 2, "clear": 3}
FEATURES = (
    "cos_name", "cos_addr", "cos_comb", "rank_r1", "rank_r2", "hit_r4", "rev_rank",
    "final_rank", "cand_source", "n_cand", "cos_gap_top", "cos_rank_in_s1",
    "cos_gap_owner", "n_rivals",
    "name_tsr", "name_ratio", "name_partial", "core_tsr", "core_ratio", "legal_eq",
    "addr_tsr", "addr_tsort", "addr_partial",
    "pc_eq", "pc_both", "hn_eq", "hn_both", "digits_jacc", "numerals_eq",
    "tier_a", "tier_b", "freq_a", "freq_b", "len_a", "len_b",
    # Script-independent name similarity (experiments/LOG.md H1): ~25% of India S2
    # names are in an Indic script while S1 is Latin, so the string features above say
    # nothing for those pairs.
    "sk_tsr", "sk_ratio", "sk_partial", "skc_tsr", "script_mix",
    # Address number agreement (H2): near-identical names at `b 129` vs `c 129`.
    "num_match", "num_conflict", "num_overlap", "num_first_eq", "askel_tsr",
    # Rarity-weighted token agreement on name (H5) and address (H6): shared city words
    # must not outvote one conflicting distinctive word.
    "idf_jacc", "unm_idf_a", "unm_idf_b", "unm_n_a", "unm_n_b",
    "a_idf_jacc", "a_unm_idf_a", "a_unm_idf_b", "a_unm_n_a", "a_unm_n_b",
    # Rank from R5, the name-skeleton retriever (null -> -1 when R5 did not find it).
    "rank_r5",
)
# Columns derived once per entity in _text_index, then joined onto both pair sides.
DERIVED_COLS = ("sk", "skc", "nonlatin", "askel", "nums", "name_toks", "addr_toks")
_NUM_RE = re.compile(r"\d+[a-z]?")
# Two skeleton tokens agree when equal, or (both longer than 2) at rapidfuzz ratio >= this.
TOKEN_MATCH_RATIO = 80


def model_path(cfg) -> Path:
    return Path(cfg.paths.artifacts) / "stage3_model.joblib"


def val_scores_path(cfg) -> Path:
    return Path(cfg.paths.artifacts) / "train" / "stage3_val_scores.parquet"


def test_scores_path(cfg) -> Path:
    return Path(cfg.paths.artifacts) / "test" / "stage3_test_scores.parquet"


def best_path(cfg) -> Path:
    return Path(cfg.paths.reports) / "stage3_best.json"


def _norm_text(cfg, split: str) -> pl.LazyFrame:
    return (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")
            .select("entity_id", "country", *TEXT_COLS))


def _text_index(cfg, split: str, ids: pl.Series) -> pl.DataFrame:
    """Per-entity text plus derived columns, for the entities in `ids` only.

    The derived columns (skeletons, number tokens, token lists) are computed once per
    entity rather than once per pair: an entity appears in up to ~100 pairs. Only
    entities that occur in a candidate pair are derived, about 1.1M of the 12.5M
    records: deriving all of them held ~12 GB and was killed on a 16 GB machine.
    """
    return derive_text(_norm_text(cfg, split)
                       .join(ids.to_frame("entity_id").lazy(), on="entity_id", how="semi")
                       .collect())


def _pair_entities(cfg, split: str, s1_ids: pl.Series | None = None) -> pl.Series:
    """Distinct entity ids on either side of the split's candidate pairs."""
    lf = pl.scan_parquet([str(p) for p in _part_files(cfg, split)])
    if s1_ids is not None:
        lf = lf.filter(pl.col("s1_id").is_in(s1_ids.implode()))
    return (lf.select(pl.concat_list("s1_id", "cand_id").alias("entity_id"))
            .explode("entity_id").unique().collect().get_column("entity_id"))


# Rows per worker task in derive_text; below twice this it runs in-process.
DERIVE_CHUNK_ROWS = 250_000


def _derive_chunk(chunk: pl.DataFrame) -> pl.DataFrame:
    """DERIVED_COLS for one chunk; module-level so worker processes can run it.

    Returns a Polars frame rather than Python lists: over 12.5M records the lists alone
    run to several GB, and returning them from workers doubles that and swaps a 16 GB
    machine (measured: the first promotion run stalled for 50 min in the kernel).
    """
    names = chunk.get_column("name_norm").fill_null("").to_list()
    cores = chunk.get_column("name_core").fill_null("").to_list()
    addrs = chunk.get_column("address_norm").fill_null("").to_list()
    sk = [skeleton(x) for x in names]
    askel = [skeleton(x) for x in addrs]
    lst = pl.List(pl.String)
    return pl.DataFrame([
        pl.Series("sk", sk),
        pl.Series("skc", [skeleton(x) for x in cores]),
        pl.Series("nonlatin", [int(not x.isascii()) for x in names], dtype=pl.Int8),
        pl.Series("askel", askel),
        pl.Series("nums", [_NUM_RE.findall(transliterate(x).lower()) for x in addrs], dtype=lst),
        # Token lists are the skeleton's distinct words, in order.
        pl.Series("name_toks", [list(dict.fromkeys(x.split())) for x in sk], dtype=lst),
        pl.Series("addr_toks", [list(dict.fromkeys(x.split())) for x in askel], dtype=lst),
    ])


def derive_text(text: pl.DataFrame) -> pl.DataFrame:
    """Add DERIVED_COLS to a frame holding entity_id, country and TEXT_COLS.

    Transliteration is Python per record (~70 us), which is ~15 min over the 12.5M
    train records on one core, so large frames are split across processes.
    """
    cols = ["name_norm", "name_core", "address_norm"]
    if text.height < 2 * DERIVE_CHUNK_ROWS:
        derived = _derive_chunk(text.select(cols))
    else:
        chunks = (text.slice(i, DERIVE_CHUNK_ROWS).select(cols)
                  for i in range(0, text.height, DERIVE_CHUNK_ROWS))
        # spawn, not fork: a forked child inherits Polars' thread pool in whatever state
        # it was in and deadlocks on first use (measured: hung at 0% CPU). Capped like
        # corpus_idf: one worker per core held ~0.6 GB each and swapped a 16 GB M5.
        with ProcessPoolExecutor(max_workers=derive_workers(),
                                 mp_context=multiprocessing.get_context("spawn")) as pool:
            derived = pl.concat(pool.map(_derive_chunk, chunks))
    return pl.concat([text, derived], how="horizontal")


def derive_workers() -> int:
    """Processes for derive_text; BER_DERIVE_WORKERS overrides."""
    default = min(IDF_MAX_WORKERS, os.cpu_count() or 1)
    return max(1, int(os.environ.get("BER_DERIVE_WORKERS", default)))


def _idf_from_counts(counts: pl.DataFrame, n: pl.DataFrame,
                     col: str) -> dict[str, dict[str, float]]:
    """country -> token -> log(N / df) from (country, col, df) and (country, n) frames."""
    df = (counts.join(n, on="country")
          .with_columns((pl.col("n").cast(pl.Float64) / pl.col("df")).log().alias("idf")))
    out: dict[str, dict[str, float]] = {c: {} for c in n["country"].to_list()}
    for (country,), grp in df.group_by("country"):
        out[country] = dict(zip(grp[col].to_list(), grp["idf"].to_list()))
    return out


def _doc_freq(text: pl.DataFrame, col: str) -> pl.DataFrame:
    # Token lists are already distinct per record, so a token count is its df.
    return (text.select("country", col).explode(col).drop_nulls(col)
            .group_by("country", col).agg(pl.len().alias("df")))


def token_idf(text: pl.DataFrame, col: str) -> dict[str, dict[str, float]]:
    """country -> token -> log(N / df), over every record of `text` in the country.

    Unsupervised document frequency, so train and test each compute their own from
    their own records. Per country because "mumbai" is rare in the US and everywhere in
    India.
    """
    return _idf_from_counts(_doc_freq(text, col),
                            text.group_by("country").agg(pl.len().alias("n")), col)


def _chunk_doc_freq(path: str, offset: int,
                    length: int) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """(n, name df, address df) of one row slice of norm.parquet.

    The worker reads its own slice, so the parent never holds or pickles the corpus.
    """
    chunk = (pl.scan_parquet(path).slice(offset, length)
             .select("country", "name_norm", "name_core", "address_norm").collect())
    d = pl.concat([chunk.select("country"), _derive_chunk(chunk)], how="horizontal")
    return (d.group_by("country").agg(pl.len().alias("n")),
            _doc_freq(d, "name_toks"), _doc_freq(d, "addr_toks"))


# Worker cap for corpus_idf. Each spawned worker imports the stack and holds one
# chunk (~0.6 GB measured); 12 of them plus the parent reached 12.7 GB on a 16 GB box.
IDF_MAX_WORKERS = 6


def corpus_idf(cfg, split: str) -> dict[str, dict[str, dict[str, float]]]:
    """Name and address IDF over EVERY record of the split, not just paired entities.

    Streamed: workers read one slice each and return only token counts, so peak memory
    is the counts plus one chunk per worker, never the derived columns of all records.
    """
    path = str(Path(cfg.paths.artifacts) / split / "norm.parquet")
    n_rows = pl.scan_parquet(path).select(pl.len()).collect().item()
    offsets = list(range(0, n_rows, DERIVE_CHUNK_ROWS))
    ns, names, addrs = [], [], []
    workers = min(IDF_MAX_WORKERS, os.cpu_count() or 1, max(len(offsets), 1))
    # spawn, not fork: see derive_text.
    with ProcessPoolExecutor(max_workers=workers,
                             mp_context=multiprocessing.get_context("spawn")) as pool:
        for n, name_df, addr_df in pool.map(_chunk_doc_freq, [path] * len(offsets), offsets,
                                            [DERIVE_CHUNK_ROWS] * len(offsets)):
            ns.append(n); names.append(name_df); addrs.append(addr_df)
    n = pl.concat(ns).group_by("country").agg(pl.col("n").sum())

    def total(frames: list[pl.DataFrame], col: str) -> pl.DataFrame:
        return pl.concat(frames).group_by("country", col).agg(pl.col("df").sum())
    return {"name": _idf_from_counts(total(names, "name_toks"), n, "name_toks"),
            "addr": _idf_from_counts(total(addrs, "addr_toks"), n, "addr_toks")}


def _fuzz(left: pl.Series, right: pl.Series, scorer) -> np.ndarray:
    """Elementwise rapidfuzz score in C++ across every core, 0-1."""
    if left.len() == 0:
        return np.zeros(0, dtype=np.float32)
    out = process.cpdist(left.fill_null("").to_list(), right.fill_null("").to_list(),
                         scorer=scorer, workers=-1)
    return np.asarray(out, dtype=np.float32) / 100.0


def _jaccard(a: pl.Series, b: pl.Series) -> np.ndarray:
    """Set Jaccard of two list[str] columns; 0 when either side is empty.

    Polars set ops rather than a Python loop: ~5x faster, identical values.
    """
    df = pl.DataFrame({"a": a, "b": b})
    ratio = df.select(
        pl.when((pl.col("a").list.len().fill_null(0) > 0)
                & (pl.col("b").list.len().fill_null(0) > 0))
        .then(pl.col("a").list.set_intersection("b").list.len().cast(pl.Float32)
              / pl.col("a").list.set_union("b").list.len().cast(pl.Float32))
        .otherwise(0.0)).to_series()
    return ratio.fill_null(0.0).to_numpy().astype(np.float32)


def _num_agreement(a: list, b: list) -> tuple[np.ndarray, ...]:
    """Per pair: matching / conflicting number tokens, overlap coefficient, first equal."""
    n = len(a)
    match = np.zeros(n, np.float32)
    conflict = np.zeros(n, np.float32)
    overlap = np.full(n, -1.0, np.float32)
    first_eq = np.full(n, -1.0, np.float32)

    def strip0(x: str) -> str:
        return x.lstrip("0") or "0"     # "0019" and "19" are one number

    for i, (x, y) in enumerate(zip(a, b)):
        if not x or not y:
            continue
        sx, sy = {strip0(v) for v in x}, {strip0(v) for v in y}
        inter = len(sx & sy)
        small = min(len(sx), len(sy))
        match[i], conflict[i], overlap[i] = inter, small - inter, inter / small
        first_eq[i] = float(strip0(x[0]) == strip0(y[0]))
    return match, conflict, overlap, first_eq


def _idf_agreement(a: list, b: list, countries: list,
                   idf: dict[str, dict[str, float]],
                   fallbacks: dict[str, float] | None = None) -> tuple[np.ndarray, ...]:
    """Per pair: IDF-weighted token Jaccard, max IDF of an unmatched token per side,
    and the unmatched token count per side. Tokens match fuzzily, so typos agree.

    `fallbacks` (country -> weight for a token missing from the table) is passed when
    `idf` is a per-task subset of the full table, so the fallback still comes from the
    full vocabulary.
    """
    n = len(a)
    jacc = np.full(n, -1.0, np.float32)
    unm_a, unm_b = np.zeros(n, np.float32), np.zeros(n, np.float32)
    cnt_a, cnt_b = np.zeros(n, np.float32), np.zeros(n, np.float32)

    # The same token pairs recur across thousands of candidate pairs, so each distinct
    # (x, y) is scored once. Bounded: an unbounded cache over 12M test pairs would grow
    # without limit. Only called for x != y with len(x) > 2; equal tokens and short
    # tokens are settled before reaching it.
    @lru_cache(maxsize=1 << 20)
    def near(x: str, y: str) -> bool:
        return fuzz.ratio(x, y) >= TOKEN_MATCH_RATIO

    # A token unseen in the country table (impossible for its own records) gets the
    # rarest weight the table holds. Once per country, not per pair: it scans the vocab.
    if fallbacks is None:
        fallbacks = {c: max(t.values(), default=1.0) for c, t in idf.items()}
    for i, (ta, tb, c) in enumerate(zip(a, b, countries)):
        if not ta or not tb:
            continue
        table = idf.get(c, {})
        fallback = fallbacks.get(c, 1.0)
        sa, sb = set(ta), set(tb)
        # x agrees with some y when equal (set lookup) or, for len(x) > 2, near one.
        # Same predicate as before, evaluated exact-first so most tokens skip fuzz.
        long_a = [x for x in ta if len(x) > 2]
        fuzzy_a = {x for x in long_a if x not in sb and any(near(x, y) for y in tb)}
        fuzzy_b = {y for y in tb if y not in sa and any(near(x, y) for x in long_a)}
        matched = total = 0.0
        miss_a = miss_b = 0
        worst_a = worst_b = 0.0
        for x in ta:
            w = table.get(x, fallback)
            total += w
            if x in sb or x in fuzzy_a:
                matched += w
            else:
                miss_a += 1
                worst_a = max(worst_a, w)
        for y in tb:
            w = table.get(y, fallback)
            total += w
            if y in sa or y in fuzzy_b:
                matched += w
            else:
                miss_b += 1
                worst_b = max(worst_b, w)
        n_tok = len(ta) + len(tb)
        # Every token in every record of the country has IDF 0; fall back to counts.
        jacc[i] = matched / total if total > 0 else (n_tok - miss_a - miss_b) / n_tok
        unm_a[i], unm_b[i] = worst_a, worst_b
        cnt_a[i], cnt_b[i] = miss_a, miss_b
    return jacc, unm_a, unm_b, cnt_a, cnt_b


def _idf_task(a: list, b: list, countries: list, idf: dict,
              fallbacks: dict) -> tuple[np.ndarray, ...]:
    """Worker entry point for _idf_agreement; module-level so spawn can import it."""
    return _idf_agreement(a, b, countries, idf, fallbacks)


def _idf_subset(a: list, b: list, countries: list,
                idf: dict[str, dict[str, float]]) -> dict[str, dict[str, float]]:
    """The slice of `idf` one task needs, so a worker is sent kilobytes, not the table."""
    need: dict[str, set[str]] = {}
    for ta, tb, c in zip(a, b, countries):
        if ta and tb:
            bucket = need.setdefault(c, set())
            bucket.update(ta)
            bucket.update(tb)
    out: dict[str, dict[str, float]] = {}
    for c, toks in need.items():
        table = idf.get(c, {})
        out[c] = {t: table[t] for t in toks if t in table}
    return out


# Pairs per feature chunk. Each chunk is joined to the text index and converted to
# Python lists on its own, so peak memory is one chunk's objects rather than a whole
# candidate part's (India test parts are ~2.8M pairs; converting a part at once held
# several GB of Python lists and swapped a 16 GB machine).
FEATURE_CHUNK_ROWS = int(os.environ.get("BER_FEATURE_CHUNK_ROWS", 200_000))


def feature_workers() -> int:
    """Processes for the IDF agreement loop; BER_FEATURE_WORKERS overrides."""
    default = min(6, os.cpu_count() or 1)
    return max(0, int(os.environ.get("BER_FEATURE_WORKERS", default)))


def make_feature_pool(workers: int | None = None) -> ProcessPoolExecutor | None:
    """A spawn pool for build_features, or None to run in-process."""
    workers = feature_workers() if workers is None else workers
    if workers <= 1:
        return None
    # spawn, not fork: see derive_text.
    return ProcessPoolExecutor(max_workers=workers,
                               mp_context=multiprocessing.get_context("spawn"))


def _idf_features(a: list, b: list, countries: list, idf: dict[str, dict[str, float]],
                  pool: ProcessPoolExecutor | None) -> list:
    """_idf_agreement over one chunk, split across `pool` when given.

    Returns a list of futures-or-results; resolve with _gather so the caller can do
    other work while the workers run.
    """
    if pool is None:
        return [_idf_agreement(a, b, countries, idf)]
    fallbacks = {c: max(t.values(), default=1.0) for c, t in idf.items()}
    n_tasks = max(1, pool._max_workers)
    step_ = -(-len(a) // n_tasks) if a else 1
    futs = []
    for i in range(0, len(a), step_):
        sa, sb, sc = a[i:i + step_], b[i:i + step_], countries[i:i + step_]
        futs.append(pool.submit(_idf_task, sa, sb, sc, _idf_subset(sa, sb, sc, idf),
                                fallbacks))
    return futs


def _gather(parts: list) -> tuple[np.ndarray, ...]:
    """Concatenate _idf_features results (futures or tuples) in order."""
    done = [p.result() if hasattr(p, "result") else p for p in parts]
    if not done:
        return tuple(np.zeros(0, np.float32) for _ in range(5))
    return tuple(np.concatenate([d[k] for d in done]) for k in range(5))


def build_features(cands: pl.DataFrame, text: pl.DataFrame,
                   idf: dict[str, dict[str, dict[str, float]]] | None = None,
                   pool: ProcessPoolExecutor | None = None) -> pl.DataFrame:
    """Pair features for one candidate block. Returns s1_id, cand_id and FEATURES.

    Every feature is computed from the pair and from the candidate lists already in
    the block, never from labels, so the same code serves train and test.
    """
    if idf is None:
        idf = {"name": token_idf(text, "name_toks"), "addr": token_idf(text, "addr_toks")}
    # Window features need the whole block (every candidate of an S1, every rival of a
    # candidate), and they only read `cands`, so they are computed before chunking.
    # Everything after is per pair, so row chunks give identical values.
    if "rank_r5" not in cands.columns:
        # Candidates merged before R5 existed: no R5 hit for any pair.
        cands = cands.with_columns(pl.lit(None, dtype=pl.Int32).alias("rank_r5"))
    windowed = cands.with_columns(
        pl.len().over("s1_id").alias("n_cand"),
        (pl.col("cos_comb").max().over("s1_id") - pl.col("cos_comb")).alias("cos_gap_top"),
        pl.col("cos_comb").rank("ordinal", descending=True).over("s1_id")
          .alias("cos_rank_in_s1"),
        # Competing owners within the block: how far this S1 is behind the best S1 that
        # also retrieved this candidate. Parts hold whole s1 blocks, not whole cand
        # blocks, so this sees only rivals in the same part (R4's rev_rank covers the rest).
        (pl.col("cos_comb").max().over("cand_id") - pl.col("cos_comb")).alias("cos_gap_owner"),
        pl.len().over("cand_id").alias("n_rivals"),
    )
    lookup = text.select("entity_id", *TEXT_COLS, *DERIVED_COLS)
    out = [_pair_features(windowed.slice(i, FEATURE_CHUNK_ROWS), lookup, idf, pool)
           for i in range(0, windowed.height, FEATURE_CHUNK_ROWS)]
    if not out:
        return _pair_features(windowed, lookup, idf, None)
    return pl.concat(out)


def _pair_features(chunk: pl.DataFrame, lookup: pl.DataFrame,
                   idf: dict[str, dict[str, dict[str, float]]],
                   pool: ProcessPoolExecutor | None) -> pl.DataFrame:
    """Per-pair features for one row chunk of a windowed candidate block."""
    cols = (*TEXT_COLS, *DERIVED_COLS)
    df = chunk
    for suffix, key in {"a": "s1_id", "b": "cand_id"}.items():
        df = df.join(lookup.rename({c: f"{c}_{suffix}" for c in cols} | {"entity_id": key}),
                     on=key, how="left")
    # The IDF loop is the slow part (pure Python); start it on the workers first and
    # compute the rapidfuzz features (already multi-core C++) while it runs.
    countries = df["country"].to_list()
    idf_jobs = {prefix: _idf_features(df[f"{col}_a"].to_list(), df[f"{col}_b"].to_list(),
                                      countries, table, pool)
                for prefix, col, table in (("", "name_toks", idf["name"]),
                                           ("a_", "addr_toks", idf["addr"]))}
    feats = {
        "name_tsr": _fuzz(df["name_norm_a"], df["name_norm_b"], fuzz.token_set_ratio),
        "name_ratio": _fuzz(df["name_norm_a"], df["name_norm_b"], fuzz.ratio),
        "name_partial": _fuzz(df["name_norm_a"], df["name_norm_b"], fuzz.partial_ratio),
        "core_tsr": _fuzz(df["name_core_a"], df["name_core_b"], fuzz.token_set_ratio),
        "core_ratio": _fuzz(df["name_core_a"], df["name_core_b"], fuzz.ratio),
        "addr_tsr": _fuzz(df["address_norm_a"], df["address_norm_b"], fuzz.token_set_ratio),
        "addr_tsort": _fuzz(df["address_norm_a"], df["address_norm_b"], fuzz.token_sort_ratio),
        "addr_partial": _fuzz(df["address_norm_a"], df["address_norm_b"], fuzz.partial_ratio),
        "digits_jacc": _jaccard(df["digit_groups_a"], df["digit_groups_b"]),
        "sk_tsr": _fuzz(df["sk_a"], df["sk_b"], fuzz.token_set_ratio),
        "sk_ratio": _fuzz(df["sk_a"], df["sk_b"], fuzz.ratio),
        "sk_partial": _fuzz(df["sk_a"], df["sk_b"], fuzz.partial_ratio),
        "skc_tsr": _fuzz(df["skc_a"], df["skc_b"], fuzz.token_set_ratio),
        "askel_tsr": _fuzz(df["askel_a"], df["askel_b"], fuzz.token_set_ratio),
    }
    for name, arr in zip(("num_match", "num_conflict", "num_overlap", "num_first_eq"),
                         _num_agreement(df["nums_a"].to_list(), df["nums_b"].to_list())):
        feats[name] = arr
    for prefix, jobs in idf_jobs.items():
        for name, arr in zip(("idf_jacc", "unm_idf_a", "unm_idf_b", "unm_n_a", "unm_n_b"),
                             _gather(jobs)):
            feats[prefix + name] = arr

    def eq(col: str) -> pl.Expr:
        return (pl.col(f"{col}_a") == pl.col(f"{col}_b")).fill_null(False).cast(pl.Int8)

    def both(col: str) -> pl.Expr:
        return (pl.col(f"{col}_a").is_not_null() & pl.col(f"{col}_b").is_not_null()
                & (pl.col(f"{col}_a") != "") & (pl.col(f"{col}_b") != "")).cast(pl.Int8)

    out = df.with_columns(
        eq("name_legal").alias("legal_eq"),
        eq("postcode_guess").alias("pc_eq"), both("postcode_guess").alias("pc_both"),
        eq("house_number").alias("hn_eq"), both("house_number").alias("hn_both"),
        (pl.col("name_numerals_a").list.sort() == pl.col("name_numerals_b").list.sort())
          .fill_null(False).cast(pl.Int8).alias("numerals_eq"),
        pl.col("addr_tier_a").replace_strict(TIERS, default=-1).alias("tier_a"),
        pl.col("addr_tier_b").replace_strict(TIERS, default=-1).alias("tier_b"),
        pl.col("name_freq_a").alias("freq_a"), pl.col("name_freq_b").alias("freq_b"),
        pl.col("name_norm_a").str.len_chars().alias("len_a"),
        pl.col("name_norm_b").str.len_chars().alias("len_b"),
        (pl.col("nonlatin_a").fill_null(0) + pl.col("nonlatin_b").fill_null(0))
          .alias("script_mix"),
        *[pl.Series(k, v) for k, v in feats.items()],
    )
    return out.select("s1_id", "cand_id",
                      *[pl.col(f).cast(pl.Float32).fill_null(-1.0) for f in FEATURES])


def model_features(cfg) -> tuple[str, ...]:
    """FEATURES minus `stage3.drop_features`.

    Some features depend on how densely a split was searched (rivals per candidate, R4
    hits): a train search capped to a sample of S1 sees far fewer rivals than the
    uncapped test search, so the model learns values test never produces. Dropping them
    trades a little val score for a model that transfers.
    """
    drop = set(cfg.stage3.get("drop_features", None) or [])
    unknown = drop - set(FEATURES)
    if unknown:
        raise ValueError(f"stage3.drop_features names unknown features: {sorted(unknown)}")
    return tuple(f for f in FEATURES if f not in drop)


def _matrix(frame: pl.DataFrame, features: tuple[str, ...] = FEATURES) -> np.ndarray:
    return frame.select(features).to_numpy().astype(np.float32, copy=False)


def _new_model(cfg, max_iter: int | None = None) -> HistGradientBoostingClassifier:
    m = cfg.stage3.model
    return HistGradientBoostingClassifier(
        learning_rate=float(m.learning_rate),
        max_iter=int(max_iter if max_iter is not None else m.max_iter),
        max_leaf_nodes=int(m.max_leaf_nodes), min_samples_leaf=int(m.min_samples_leaf),
        l2_regularization=float(m.l2_regularization),
        early_stopping=max_iter is None, validation_fraction=0.1,
        n_iter_no_change=20, random_state=int(cfg.seed))


def _half(ids: pl.Series, seed: int) -> np.ndarray:
    """0/1 per s1_id by md5, so both halves hold whole entities."""
    from src.stage2_search import _md5_hex
    keys = _md5_hex(ids.to_list(), f"{seed}:stage3:")
    return (keys.str.slice(-1).str.to_integer(base=16) % 2).to_numpy()


def _train_ids(cfg, mode: str) -> tuple[list[str], dict[str, set[str]], list[str]]:
    """Searched val entities, their truth, and the countries covered.

    "Searched" is read from the forward search parts on disk, not re-derived from the
    config: a train search run under one `query_cap_per_country` stays valid after the
    cap changes for test, and an entity no retriever ever queried must not be scored as
    a miss. `mode` is unused beyond the signature every stage shares.
    """
    from src.stage2_search import search_dir
    adir = Path(cfg.paths.artifacts) / "train"
    fwd = [p for rid in ("R1", "R2", "R3")
           for p in (search_dir(cfg, "train") / rid).rglob("part.parquet")]
    if not fwd:
        raise FileNotFoundError("no train search parts; run --stage 2 --split train")
    searched = (pl.scan_parquet(fwd).select("s1_id").unique().collect()
                .get_column("s1_id"))
    val = (pl.scan_parquet(adir / "split.parquet").filter(pl.col("split") == "val")
           .collect().get_column("entity_id"))
    ids = searched.filter(searched.is_in(val.implode())).sort()
    countries = (pl.scan_parquet(adir / "norm.parquet")
                 .filter(pl.col("entity_id").is_in(ids.implode()))
                 .select(pl.col("country").unique()).collect().get_column("country"))
    gt = (pl.scan_parquet(adir / "gt_links.parquet")
          .filter(pl.col("s1_id").is_in(ids.implode())).collect())
    truth: dict[str, set[str]] = {}
    for a, b in zip(gt["s1_id"].to_list(), gt["match_id"].to_list()):
        truth.setdefault(a, set()).add(b)
    return ids.to_list(), truth, sorted(countries.to_list())


def _run_train(cfg, mode: str, metrics: dict) -> dict:
    all_s1, truth, countries = _train_ids(cfg, mode)
    id_set = pl.Series(all_s1).implode()
    idf = corpus_idf(cfg, "train")
    text = _text_index(cfg, "train", _pair_entities(cfg, "train", pl.Series(all_s1)))
    frames = []
    pool = make_feature_pool()
    with step("stage3 features split=train"):
        try:
            for part in _part_files(cfg, "train"):
                c = pl.read_parquet(part).filter(pl.col("s1_id").is_in(id_set))
                if c.height:
                    frames.append(build_features(c, text, idf, pool))
        finally:
            if pool is not None:
                pool.shutdown()
    del text
    feats = pl.concat(frames)
    del frames
    gt = pl.DataFrame([(a, b) for a, bs in truth.items() for b in bs],
                      schema=["s1_id", "cand_id"], orient="row")
    feats = (feats.join(gt.with_columns(pl.lit(1, pl.Int8).alias("y")),
                        on=["s1_id", "cand_id"], how="left")
             .with_columns(pl.col("y").fill_null(0)))
    half = _half(feats["s1_id"], int(cfg.seed))
    used = model_features(cfg)
    X, y = _matrix(feats, used), feats["y"].to_numpy()
    metrics.update({"countries": countries, "n_entities": len(all_s1),
                    "n_features": len(used), "dropped_features": sorted(set(FEATURES) - set(used)),
                    "n_pairs": int(feats.height), "n_pos": int(y.sum()),
                    "n_truth_links": int(gt.height),
                    "candidate_recall": float(y.sum() / max(gt.height, 1))})

    with step("stage3 fit half A"):
        model = _new_model(cfg).fit(X[half == 0], y[half == 0])
    n_iter = int(model.n_iter_)
    metrics["n_iter"] = n_iter

    # Tune the decision on half B, out of sample.
    b_mask = half == 1
    scored_b = feats.filter(pl.Series(b_mask)).select("s1_id", "cand_id").with_columns(
        pl.Series("score", model.predict_proba(X[b_mask])[:, 1].astype(np.float64)))
    b_ids = pl.Series(all_s1)
    b_ids = b_ids.filter(pl.Series(_half(b_ids, int(cfg.seed)) == 1)).to_list()
    truth_b = {q: truth[q] for q in b_ids if q in truth}
    run_d3 = not bool(cfg.stage2.get("one_owner_unsafe", False))
    with step("stage3 tune half B"):
        table, best = tune({"GBM": scored_b}, truth_b, cfg, run_d3, b_ids,
                           section=cfg.stage3)
    best = {k: best[k] for k in ("score", "rule", "t1", "t2", "alpha", "macro_f05")}
    pred = _apply_best(scored_b, best)
    # Out-of-sample scores for src.evaluate_layers: the saved model is refit on both
    # halves, so re-scoring val with it later would be in-sample and flatter the model.
    write_parquet(scored_b.with_columns(
                      pl.Series("y", y[b_mask]).cast(pl.Int8)),
                  val_scores_path(cfg),
                  metadata={"config_hash": cfg.hash, "stage": "3", "half": "B"})
    singles = [q for q in b_ids if not truth_b.get(q)]
    full_pred = {q: pred.get(q, set()) for q in b_ids}
    full_truth = {q: truth_b.get(q, set()) for q in b_ids}
    metrics["breakdown"] = f05_breakdown(full_pred, full_truth, singles)
    metrics["macro_f05_recomputed"] = macro_f05(full_pred, full_truth)
    metrics["all_empty_baseline"] = len(singles) / max(len(b_ids), 1)
    metrics["best"] = best
    imp = _importance(model, X[b_mask][:20000], y[b_mask][:20000], int(cfg.seed), used)
    metrics["feature_importance_top"] = imp[:12]

    with step("stage3 refit on all"):
        final = _new_model(cfg, max_iter=n_iter).fit(X, y)
    model_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": used, "config_hash": cfg.hash}, model_path(cfg))
    write_json(best, best_path(cfg))
    _write_report(cfg, metrics, table)
    return metrics


def _importance(model, X: np.ndarray, y: np.ndarray, seed: int,
                features: tuple[str, ...]) -> list[list]:
    """Permutation importance on a small held-out slice (AUC drop), for the report."""
    from sklearn.inspection import permutation_importance
    if len(np.unique(y)) < 2:
        return []
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=2,
                               random_state=seed, n_jobs=1)
    order = np.argsort(-r.importances_mean)
    return [[features[i], round(float(r.importances_mean[i]), 4)] for i in order]


def _write_report(cfg, metrics: dict, table: pl.DataFrame) -> None:
    b, bd = metrics["best"], metrics["breakdown"]
    lines = ["# Stage 3 pair classifier (train val, out-of-sample half)", "",
             f"Countries: {', '.join(metrics['countries'])}. "
             f"{metrics['n_entities']:,} entities, {metrics['n_pairs']:,} candidate pairs, "
             f"candidate recall {metrics['candidate_recall']:.4f}.",
             f"Model: HistGradientBoosting, {metrics['n_iter']} iterations, "
             f"{metrics['n_features']} features. Fit on half A, decision tuned and scored on half B.",
             "", f"All-empty baseline (half B): {metrics['all_empty_baseline']:.4f}", "",
             "| rule | t1 | t2 | alpha | macro F0.5 |", "| --- | --- | --- | --- | --- |"]
    for row in (table.sort("macro_f05", descending=True)
                .unique(subset=["rule"], keep="first", maintain_order=True)
                .iter_rows(named=True)):
        t2 = "-" if row["t2"] is None else f"{row['t2']:.3f}"
        al = "-" if row["alpha"] is None else f"{row['alpha']:.2f}"
        lines.append(f"| {row['rule']} | {row['t1']:.3f} | {t2} | {al} "
                     f"| {row['macro_f05']:.4f} |")
    lines += ["", f"Best: **{b['rule']}** at macro F0.5 **{b['macro_f05']:.4f}** "
                  f"(pair precision {bd['pair_precision']:.3f}, "
                  f"recall {bd['pair_recall']:.3f}).", "",
              "Top features (permutation AUC drop):", ""]
    lines += [f"- {n}: {v}" for n, v in metrics["feature_importance_top"]]
    Path(cfg.paths.reports).mkdir(parents=True, exist_ok=True)
    (Path(cfg.paths.reports) / "stage3_model.md").write_text("\n".join(lines) + "\n")


def _run_test(cfg, metrics: dict) -> dict:
    from src.stage2_merge import write_candidate_tsv
    if not (model_path(cfg).exists() and best_path(cfg).exists()):
        raise FileNotFoundError("run --stage 3 --split train first: test applies the "
                                "model and rule fitted on train labels")
    bundle = joblib.load(model_path(cfg))
    used = tuple(bundle["features"])
    if not set(used) <= set(FEATURES):
        raise ValueError("saved model uses features this code does not build; retrain")
    model, best = bundle["model"], json.loads(best_path(cfg).read_text())
    metrics["best"] = best
    idf = corpus_idf(cfg, "test")
    pred: dict[str, set[str]] = {}
    scored_parts: list[pl.DataFrame] = []
    # One country at a time: the text index is the memory peak of this stage, and
    # holding every country's (India + US + France, ~8M entities with token lists) at
    # once needed 12-18 GB and swapped a 16 GB machine. A candidate part holds one
    # country's pairs only, so per-country indexes give identical features.
    by_country: dict[str, list[Path]] = {}
    for part in _part_files(cfg, "test"):
        by_country.setdefault(part.parent.name, []).append(part)
    if "rank_r5" in used:
        # A model that learned from R5 ranks, applied to candidates without R5, would
        # see rank_r5 = -1 on every pair and underscore exactly the pairs R5 exists for.
        n_r5 = (pl.scan_parquet([str(p) for ps in by_country.values() for p in ps],
                                missing_columns="insert")
                .select(pl.col("rank_r5").is_not_null().sum()).collect().item()
                if by_country else 0)
        if not n_r5:
            raise ValueError("model uses rank_r5 but test candidates have no R5 hits: run "
                             "--stage 2 --split test --retrievers R5 --resume, then --stage 2m")
    pool = make_feature_pool()
    try:
        for country_dir, parts in sorted(by_country.items()):
            parts = [p for p in parts if pl.scan_parquet(p).select(pl.len()).collect().item()]
            if not parts:
                # A country with no candidates (merge skipped it) predicts nothing;
                # its entities still get empty rows from write_submission.
                continue
            with step(f"stage3 score+decide split=test {country_dir}"):
                ids = (pl.scan_parquet([str(p) for p in parts])
                       .select(pl.concat_list("s1_id", "cand_id").alias("entity_id"))
                       .explode("entity_id").unique().collect().get_column("entity_id"))
                text = _text_index(cfg, "test", ids)
                del ids
                for part in parts:
                    f = build_features(pl.read_parquet(part), text, idf, pool)
                    scored = f.select("s1_id", "cand_id").with_columns(
                        pl.Series("score", model.predict_proba(_matrix(f, used))[:, 1].astype(np.float64)))
                    del f
                    # Parts hold complete s1 blocks, so per-entity rules see every candidate.
                    pred.update(_apply_best(scored, best))
                    scored_parts.append(scored)
                    gc.collect()
                del text
                gc.collect()
    finally:
        if pool is not None:
            pool.shutdown()
    # Saved so a different decision rule can be applied to test without re-scoring:
    # python -m src.redecide --t1 ... (seconds instead of the whole stage).
    if scored_parts:
        write_parquet(pl.concat(scored_parts), test_scores_path(cfg),
                      metadata={"config_hash": cfg.hash, "stage": "3", "split": "test"})
    del scored_parts
    all_s1 = _all_s1(cfg, "test")
    out = Path(cfg.paths.output) / "matching_results.tsv"
    write_submission(pred, all_s1, str(out))
    metrics["submission"] = {"path": str(out), "rows": len(all_s1)}
    metrics["n_predicted_non_empty"] = sum(1 for s in all_s1 if pred.get(s))
    metrics["candidate_tsv"] = write_candidate_tsv(cfg, "test")
    return metrics


def run(cfg, split: str, mode: str) -> dict:
    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash}
    if split == "train":
        return _run_train(cfg, mode, metrics)
    return _run_test(cfg, metrics)
