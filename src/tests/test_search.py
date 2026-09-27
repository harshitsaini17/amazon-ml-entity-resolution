"""Retriever tests.

`topk` is the only place in Phase A where a cosine is computed at scale, so its
contract is worth pinning hard: exactness (it must return the true nearest
neighbours, not approximations), determinism (identical ties broken identically
across runs), and safety on the degenerate inputs that real data produces --
zero-vector queries from empty addresses, and k larger than the pool.
"""
from __future__ import annotations

import shutil
import numpy as np
import scipy.sparse as sp
from sklearn.preprocessing import normalize

from src.stage2_search import hit_ranks, pool_matrix_t, topk, topk_t


def _m(rows) -> sp.csr_matrix:
    return normalize(sp.csr_matrix(np.array(rows, dtype=np.float32)), norm="l2").tocsr()


# --- the four tests the plan specifies -----------------------------------------

def test_topk_returns_exact_nearest_neighbour():
    q = _m([[1, 0, 0]])
    pool = _m([[0, 1, 0], [1, 0, 0], [1, 1, 0]])
    qi, pi, cos = topk(q, pool, k=1, threads=1)
    assert pi.tolist() == [1] and np.allclose(cos, [1.0], atol=1e-5)


def test_topk_respects_k_and_orders_by_similarity():
    q = _m([[1, 1, 0]])
    pool = _m([[1, 1, 0], [1, 0.9, 0], [0, 0, 1]])
    qi, pi, cos = topk(q, pool, k=2, threads=1)
    assert len(pi) == 2
    assert cos[0] >= cos[1]
    assert 2 not in pi.tolist()            # orthogonal record excluded


def test_zero_query_vector_returns_no_hits_without_crashing():
    # Review Focus 5: an S1 with an empty address has a zero address vector.
    q = sp.csr_matrix((1, 3), dtype=np.float32)
    qi, pi, cos = topk(q, _m([[1, 0, 0]]), k=5, threads=1)
    assert len(pi) == 0


def test_k_larger_than_pool_is_safe():
    qi, pi, cos = topk(_m([[1, 0, 0]]), _m([[1, 0, 0]]), k=50, threads=1)
    assert len(pi) == 1


# --- exactness against a dense reference --------------------------------------

def test_topk_matches_a_dense_brute_force_reference():
    """Differential test. sp_matmul_topn is a sparse kernel with its own pruning;
    the only way to know it is returning true top-k is to compare against the dense
    product on data small enough to compute both ways."""
    rng = np.random.default_rng(42)
    dense_q = rng.random((7, 12), dtype=np.float32)
    dense_p = rng.random((23, 12), dtype=np.float32)
    dense_q[dense_q < 0.7] = 0.0                  # make it genuinely sparse
    dense_p[dense_p < 0.7] = 0.0
    q = normalize(sp.csr_matrix(dense_q), norm="l2").tocsr()
    pool = normalize(sp.csr_matrix(dense_p), norm="l2").tocsr()

    k = 4
    qi, pi, cos = topk(q, pool, k=k, threads=1)
    full = (q @ pool.T).toarray()
    for row in range(q.shape[0]):
        want = sorted((c for c in full[row] if c > 0), reverse=True)[:k]
        got = sorted(cos[qi == row].tolist(), reverse=True)
        assert np.allclose(got, want, atol=1e-5), f"row {row}: {got} != {want}"


# --- determinism ---------------------------------------------------------------

def test_tied_hits_come_back_in_ascending_pool_index():
    """Ordering *within* a tie is ours to guarantee: the kernel emits tied hits in
    descending pool index, and we lexsort to ascending so a library upgrade cannot
    quietly reorder stored candidate sets.

    Which tied records survive the k cutoff is a separate question and is NOT ours:
    with three identical pool records and k=2, the kernel chooses the two it keeps.
    See test_tie_selection_is_stable_across_threads_and_repeats for what we rely on.
    """
    q = _m([[1, 1, 0]])
    pool = _m([[1, 1, 0], [1, 1, 0], [1, 1, 0]])
    qi, pi, cos = topk(q, pool, k=2, threads=1)
    assert np.allclose(cos, [1.0, 1.0], atol=1e-5)      # a genuine tie
    assert pi.tolist() == sorted(pi.tolist())           # ascending, whichever two


def test_tie_selection_is_stable_across_threads_and_repeats():
    """The spec requires re-running a stage to produce identical output. Tie selection
    at the k cutoff is the kernel's choice, so determinism there is a measured property
    of sparse_dot_topn 1.2.0, not something our code enforces. Pinned here so an
    upgrade that breaks it fails loudly instead of silently changing candidate sets."""
    q = _m([[1, 1, 0], [1, 0, 1]])
    pool = _m([[1, 1, 0]] * 6 + [[1, 0, 1]] * 6)
    baseline = None
    for threads in (1, 2, 4, 12):
        for _ in range(2):
            got = tuple(tuple(a.tolist()) for a in topk(q, pool, k=3, threads=threads))
            baseline = baseline or got
            assert got == baseline, f"tie selection changed at threads={threads}"


def test_results_are_grouped_by_query_in_ascending_query_order():
    q = _m([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    pool = _m([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 1]])
    qi, pi, cos = topk(q, pool, k=2, threads=1)
    assert qi.tolist() == sorted(qi.tolist())
    for row in (0, 1, 2):
        block = cos[qi == row]
        assert np.all(np.diff(block) <= 1e-6), f"row {row} not descending: {block}"


# --- zero-cosine hits ----------------------------------------------------------

def test_zero_cosine_hits_are_dropped_rather_than_filling_k():
    """A pool record sharing nothing with the query is not a candidate. Keeping it
    would consume a keep_top_per_retriever slot that a real candidate needs."""
    q = _m([[1, 0, 0]])
    pool = _m([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    qi, pi, cos = topk(q, pool, k=3, threads=1)
    assert pi.tolist() == [0]
    assert np.all(cos > 0)


def test_empty_query_block_returns_empty_arrays():
    qi, pi, cos = topk(sp.csr_matrix((0, 3), dtype=np.float32), _m([[1, 0, 0]]),
                       k=5, threads=1)
    assert len(qi) == len(pi) == len(cos) == 0


def test_empty_pool_returns_empty_arrays():
    qi, pi, cos = topk(_m([[1, 0, 0]]), sp.csr_matrix((0, 3), dtype=np.float32),
                       k=5, threads=1)
    assert len(qi) == len(pi) == len(cos) == 0


# --- pre-transposed pool (user bug fix #6) ------------------------------------

def test_pretransposed_pool_gives_identical_results():
    """The per-country loop transposes the pool once and reuses it across every query
    chunk. That path has to agree with the convenience wrapper exactly, or the
    optimisation silently changes what gets retrieved."""
    q = _m([[1, 1, 0], [0, 1, 1]])
    pool = _m([[1, 1, 0], [1, 0.9, 0], [0, 0, 1], [0, 1, 1]])
    pool_t = pool_matrix_t(pool)
    a = topk(q, pool, k=3, threads=1)
    b = topk_t(q, pool_t, k=3, threads=1)
    for x, y in zip(a, b):
        assert np.array_equal(x, y)


def test_pool_matrix_t_is_csr_and_transposed():
    pool = _m([[1, 0, 0], [0, 1, 0]])
    pool_t = pool_matrix_t(pool)
    assert sp.isspmatrix_csr(pool_t)
    assert pool_t.shape == (3, 2)


# --- ranks ---------------------------------------------------------------------

def test_hit_ranks_restart_at_one_for_each_query():
    qi = np.array([0, 0, 0, 2, 2, 5], dtype=np.int64)
    assert hit_ranks(qi).tolist() == [1, 2, 3, 1, 2, 1]


def test_hit_ranks_on_empty_input():
    assert hit_ranks(np.empty(0, dtype=np.int64)).tolist() == []


# --- end-to-end run() on synthetic artifacts -----------------------------------

import polars as pl                                                    # noqa: E402
import pytest                                                          # noqa: E402
import yaml                                                            # noqa: E402
from pathlib import Path                                               # noqa: E402

from src.config import load_config                                     # noqa: E402
from src.stage2_search import (skel_k, _cap_queries, part_path, query_ids, run,  # noqa: E402
                               search_dir)

# Two countries, one of them absent from any label file, to prove the loop never
# depends on a country being known in advance.
_ROWS = [
    # entity_id,   source, country, name_core,      address_norm,   addr_tier
    ("S1-1", 1, "us",     "acme traders",   "12 mg road",   "clear"),
    ("S1-2", 1, "us",     "beta foods",     "9 park ave",   "clear"),
    ("S1-3", 1, "france", "gamma sarl",     "3 rue de la paix", "clear"),
    # "zeta" is shared with S3-2 on purpose: word tokens only match whole words, so
    # a name sharing nothing retrieves nothing and this row could not show that R1
    # queries an empty-address entity while R2 skips it. char_wb used to match it on
    # fragments ("eta" in "zeta metals"), which was noise the test depended on.
    ("S1-4", 1, "us",     "zeta corp",      "",             "empty"),
    # S1-5 exists so two entities are allocated `fit`, which is what
    # test_fit_sample_is_a_stable_subset_when_the_cap_bites needs to compare a cap of 1
    # against a cap of 2.
    ("S1-5", 1, "us",     "epsilon retail", "77 main st",   "clear"),
    ("S2-1", 2, "us",     "acme trader",    "12 mg rd",     "clear"),
    ("S2-2", 2, "us",     "beta food",      "9 park avenue", "clear"),
    ("S2-3", 2, "france", "gamma sarl",     "3 rue de la paix", "clear"),
    ("S3-1", 3, "us",     "acme traders co", "12 mg road",  "clear"),
    ("S3-2", 3, "us",     "zeta metals",    "88 industrial", "clear"),
    ("S3-3", 3, "france", "gamma",          "3 rue paix",   "clear"),
]


@pytest.fixture
def cfg(tmp_path, monkeypatch):
    """The shipped config with paths redirected, so the tuned values under test are the
    real ones. min_df drops to 1: these fixtures are too small for the shipped floor."""
    tree = yaml.safe_load(Path("configs/default.yaml").read_text())
    tree["paths"]["artifacts"] = str(tmp_path / "artifacts")
    tree["stage2"]["min_df"] = 1
    tree["stage2"]["query_chunk_rows"] = 2        # force several chunks per country
    path = tmp_path / "cfg.yaml"
    path.write_text(yaml.safe_dump(tree))
    monkeypatch.chdir(tmp_path)
    conf = load_config(path)

    for split in ("train", "test"):
        adir = Path(conf.paths.artifacts) / split
        adir.mkdir(parents=True)
        pl.DataFrame(_ROWS, orient="row",
                     schema={"entity_id": pl.String, "source": pl.Int8,
                             "country": pl.String, "name_core": pl.String,
                             "address_norm": pl.String, "addr_tier": pl.String}
                     ).with_columns(name_norm=pl.col("name_core")
                     ).write_parquet(adir / "norm.parquet")
    tdir = Path(conf.paths.artifacts) / "train"
    # S1-4 is val because it is the empty-address subject and fit_sample_size is 0, so a
    # fit entity is never queried and the invariant could not be exercised. S1-2 stays
    # fit, which keeps one row proving fit entities are excluded.
    pl.DataFrame({"entity_id": ["S1-1", "S1-2", "S1-3", "S1-4", "S1-5"],
                  "split": ["val", "fit", "val", "val", "fit"]}).write_parquet(
                      tdir / "split.parquet")
    pl.DataFrame({"s1_id": ["S1-1", "S1-1", "S1-3"],
                  "match_id": ["S2-1", "S3-1", "S2-3"],
                  "match_source": pl.Series([2, 3, 2], dtype=pl.Int8)}
                 ).write_parquet(tdir / "gt_links.parquet")
    return conf


def _part(cfg, split, rid, country) -> pl.DataFrame:
    return pl.read_parquet(part_path(cfg, split, rid, country))


def _forward_enabled(cfg) -> tuple[str, ...]:
    """Forward retrievers the config actually runs. `k_comb: 0` disables R3."""
    return tuple(rid for rid, _field, attr in
                 (("R1", "name", "k_name"), ("R2", "addr", "k_addr"), ("R3", "comb", "k_comb"))
                 if int(getattr(cfg.stage2, attr)) > 0)


def test_run_writes_a_part_per_retriever_per_country(cfg):
    run(cfg, "train", "full")
    for rid in _forward_enabled(cfg) + ("R4",):
        for country in ("us", "france"):
            assert part_path(cfg, "train", rid, country).exists(), f"{rid}/{country} missing"


def test_forward_hits_stay_inside_one_country(cfg):
    """Every retriever searches within a country. A cross-country hit means the pool was
    built wrong, and gate G1.4 (100% of true pairs share a country) would be worthless."""
    run(cfg, "train", "full")
    for rid in _forward_enabled(cfg):
        us = _part(cfg, "train", rid, "us")
        assert set(us.get_column("cand_id").to_list()) <= {"S2-1", "S2-2", "S3-1", "S3-2"}
        fr = _part(cfg, "train", rid, "france")
        assert set(fr.get_column("cand_id").to_list()) <= {"S2-3", "S3-3"}


def test_r2_skips_s1_records_with_an_empty_address(cfg):
    """S1-4 has addr_tier empty, so its address vector is all zeros and an address
    search can only return noise-free nothing. It must not appear as an R2 query."""
    metrics = run(cfg, "train", "full")
    assert "S1-4" not in _part(cfg, "train", "R2", "us").get_column("s1_id").to_list()
    assert "S1-4" in _part(cfg, "train", "R1", "us").get_column("s1_id").to_list()
    us = metrics["countries"]["us"]["retrievers"]
    assert us["R2"]["queries"] < us["R1"]["queries"]


def test_r4_queries_every_pool_record_against_all_s1(cfg):
    """R4 covers the whole pool, not the query subset: a record's true owner may sit
    outside the sampled queries and still compete for it (H2)."""
    metrics = run(cfg, "train", "full")
    rev = pl.read_parquet(Path(cfg.paths.artifacts) / "train" / "reverse_top.parquet")
    assert rev.columns == ["cand_id", "s1_id", "cos_comb", "rank"]
    assert set(rev.get_column("cand_id").to_list()) <= {
        "S2-1", "S2-2", "S2-3", "S3-1", "S3-2", "S3-3"}
    # The direct evidence that every pool record was searched. A record is queried even
    # when it returns nothing: under word tokens a pool record sharing no whole word with
    # any S1 has an orthogonal vector, so "queried" and "has a hit" are not the same
    # claim, and only the first is R4's contract.
    assert metrics["countries"]["us"]["retrievers"]["R4"]["queries"] == 4
    assert metrics["countries"]["france"]["retrievers"]["R4"]["queries"] == 2


def test_ranks_start_at_one_and_are_contiguous_per_query(cfg):
    run(cfg, "train", "full")
    part = _part(cfg, "train", "R1", "us")
    for (_s1,), grp in part.group_by(["s1_id"], maintain_order=True):
        assert grp.get_column("rank").to_list() == list(range(1, grp.height + 1))


def test_rerunning_search_produces_byte_identical_parts(cfg):
    """The spec's determinism rule, applied to the parts a re-run overwrites."""
    import hashlib

    def digest():
        out = {}
        for p in sorted(search_dir(cfg, "train").rglob("part.parquet")):
            out[str(p.relative_to(search_dir(cfg, "train")))] = hashlib.md5(
                p.read_bytes()).hexdigest()
        return out

    run(cfg, "train", "full")
    first = digest()
    run(cfg, "train", "full")
    r5 = ("R5",) if skel_k(cfg) > 0 else ()
    expected = len(_forward_enabled(cfg) + ("R4",) + r5) * 2      # retrievers x countries
    assert digest() == first and len(first) == expected


def test_test_split_runs_without_a_split_file(cfg):
    """No split.parquet outside train. Every S1 of the split is a query."""
    assert not (Path(cfg.paths.artifacts) / "test" / "split.parquet").exists()
    metrics = run(cfg, "test", "full")
    assert metrics["n_query_s1"] == 5      # no split file, so every S1 is a query
    assert metrics["fit_sample_size"] is None


def test_train_queries_are_val_only_while_the_fit_sample_is_disabled(cfg):
    """fit_sample_size is 0, so train searches val and nothing else.

    The fit sample fed Phase B, which Phase A does not build, and it measured ~73 h of
    the G2.5 projection. G2.1-G2.3 read val labels, so dropping it costs no gate.
    """
    ids = query_ids(cfg, "train", "full")
    assert ids.get_column("entity_id").is_sorted()
    assert set(ids.filter(pl.col("split") == "val").get_column("entity_id")) == {
        "S1-1", "S1-3", "S1-4"}
    assert (ids.get_column("split") == "val").all()      # S1-2 is fit, so it is absent
    assert ids.height == 3


def test_fit_sample_is_a_stable_subset_when_the_cap_bites(cfg, tmp_path):
    """The sample must not change between runs, and a smaller cap must yield a subset of
    a larger one: md5 ordering, not row order, decides."""
    tree = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    picks = {}
    for size in (1, 2):
        tree["split"]["fit_sample_size"] = size
        p = tmp_path / f"cfg{size}.yaml"
        p.write_text(yaml.safe_dump(tree))
        conf = load_config(p)
        got = query_ids(conf, "train", "full").filter(pl.col("split") == "fit")
        picks[size] = got.get_column("entity_id").to_list()
        assert query_ids(conf, "train", "full").equals(query_ids(conf, "train", "full"))
    assert set(picks[1]) < set(picks[2])


def _cfg_with(tmp_path, monkeypatch, **stage2):
    """The shipped config with stage2 overrides, paths left pointing at tmp_path."""
    tree = yaml.safe_load(Path("configs/default.yaml").read_text())
    tree["paths"]["artifacts"] = str(tmp_path / "artifacts")
    tree["stage2"].update(stage2)
    p = tmp_path / f"cfg_{'_'.join(f'{k}{v}' for k, v in stage2.items())}.yaml"
    p.write_text(yaml.safe_dump(tree))
    return load_config(p)


def _queries(n: int) -> pl.DataFrame:
    return pl.DataFrame({"entity_id": [f"S1-{i}" for i in range(n)],
                         "split": ["val"] * n})


def test_query_cap_of_zero_means_no_cap(tmp_path, monkeypatch):
    conf = _cfg_with(tmp_path, monkeypatch, query_cap_per_country=0)
    q = _queries(50)
    assert _cap_queries(q, conf).equals(q)


def test_query_cap_leaves_a_smaller_set_untouched(tmp_path, monkeypatch):
    conf = _cfg_with(tmp_path, monkeypatch, query_cap_per_country=100)
    q = _queries(7)
    assert _cap_queries(q, conf).equals(q)


def test_query_cap_truncates_and_stays_sorted_by_entity_id(tmp_path, monkeypatch):
    """Positional row indices index into the matrices, so the survivors must come back
    in entity_id order, not in md5 order."""
    conf = _cfg_with(tmp_path, monkeypatch, query_cap_per_country=10)
    got = _cap_queries(_queries(200), conf)
    assert got.height == 10
    assert got.get_column("entity_id").is_sorted()


def test_query_cap_is_deterministic_and_nests(tmp_path, monkeypatch):
    """Two runs at one cap agree, and a smaller cap is a subset of a larger one.

    Without nesting, a run at cap 5,000 and a run at cap 25,000 would search
    overlapping-but-different entities and their recall numbers would not be comparable.
    """
    q = _queries(500)
    picks = {}
    for cap in (5, 50):
        conf = _cfg_with(tmp_path, monkeypatch, query_cap_per_country=cap)
        first = _cap_queries(q, conf)
        assert first.equals(_cap_queries(q, conf))
        picks[cap] = set(first.get_column("entity_id").to_list())
    assert picks[5] < picks[50]


def test_query_cap_does_not_depend_on_row_order(tmp_path, monkeypatch):
    """A country that happens to arrive in a different order must yield the same sample,
    or the cap would silently change what gets searched when upstream sorting changes."""
    conf = _cfg_with(tmp_path, monkeypatch, query_cap_per_country=20)
    q = _queries(300)
    shuffled = q.sample(fraction=1.0, shuffle=True, seed=7)
    assert _cap_queries(q, conf).equals(_cap_queries(shuffled, conf))


def test_query_cap_applies_per_country_and_is_recorded(cfg, tmp_path):
    """A cap of 1 leaves one query in each country, not one query overall."""
    tree = yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    tree["stage2"]["query_cap_per_country"] = 1
    p = tmp_path / "cfg_cap1.yaml"
    p.write_text(yaml.safe_dump(tree))
    conf = load_config(p)
    metrics = run(conf, "train", "full")
    # Fixture train val is S1-1 and S1-4 (us) plus S1-3 (france).
    assert metrics["countries"]["us"]["queries"] == 1
    assert metrics["countries"]["us"]["queries_before_cap"] == 2
    assert metrics["countries"]["france"]["queries"] == 1
    assert metrics["countries"]["france"]["queries_before_cap"] == 1


def test_dev_mode_keeps_true_matches_and_flags_its_own_optimism(cfg):
    metrics = run(cfg, "train", "dev")
    assert metrics["mode_note"].startswith("dev numbers are optimistic")
    # S2-1 and S3-1 are true matches of S1-1, so they survive the dev pool cut.
    pool_ids = set(_part(cfg, "train", "R4", "us").get_column("cand_id").to_list())
    assert {"S2-1", "S3-1"} <= pool_ids


def test_backends_are_recorded_for_every_country(cfg):
    metrics = run(cfg, "train", "full")
    assert set(metrics["backend_by_country"]) == {"us", "france"}
    for entry in metrics["backend_by_country"].values():
        assert set(entry) == {"name", "addr"}
        assert entry["name"]["backend"] in {"tfidf", "hashing"}


def test_r3_is_skipped_when_k_comb_is_zero_and_runs_when_it_is_not(cfg, tmp_path):
    """`k_comb: 0` turns R3 off. The retriever must be skipped outright, not run with
    k=0: sp_matmul_topn corrupts the heap at k=0 rather than returning nothing."""
    import yaml as _yaml

    from src.config import load_config as _load

    metrics = run(cfg, "train", "full")
    assert int(cfg.stage2.k_comb) == 0, "shipped config is expected to disable R3"
    assert metrics["countries"]["us"]["retrievers"]["R3"] == {"skipped": "k<=0"}
    assert not part_path(cfg, "train", "R3", "us").exists()

    tree = _yaml.safe_load(Path(cfg._raw_path).read_text()) if hasattr(cfg, "_raw_path") else None
    tree = tree or _yaml.safe_load((tmp_path / "cfg.yaml").read_text())
    tree["stage2"]["k_comb"] = 5
    path = tmp_path / "cfg_r3.yaml"
    path.write_text(_yaml.safe_dump(tree))
    on = _load(path)
    metrics = run(on, "train", "full")
    assert "skipped" not in metrics["countries"]["us"]["retrievers"]["R3"]
    assert part_path(on, "train", "R3", "us").exists()


def test_retrievers_run_separately_equal_one_run_of_all(cfg):
    """Splitting a country across machines by retriever must not change any part."""
    rids = _forward_enabled(cfg) + ("R4",)
    run(cfg, "test", "full")
    whole = {(rid, c): _part(cfg, "test", rid, c) for rid in rids for c in ("us", "france")}
    shutil.rmtree(search_dir(cfg, "test"))
    for rid in rids:                        # one "machine" per retriever
        run(cfg, "test", "full", retrievers=[rid])
    for key, frame in whole.items():
        assert _part(cfg, "test", *key).equals(frame), key


def test_retrievers_subset_writes_only_those_parts(cfg):
    run(cfg, "test", "full", retrievers=["R2"])
    assert part_path(cfg, "test", "R2", "us").exists()
    assert not part_path(cfg, "test", "R1", "us").exists()
    assert not part_path(cfg, "test", "R4", "us").exists()
    # --resume with the same subset treats the country as done.
    m = run(cfg, "test", "full", resume=True, retrievers=["R2"])
    assert set(m["skipped_countries"]) == {"us", "france"}


def test_unknown_retriever_is_rejected(cfg):
    with pytest.raises(ValueError, match="unknown"):
        run(cfg, "test", "full", retrievers=["R9"])


def test_query_shards_combined_equal_one_unsharded_run(cfg):
    """Splitting R1/R2 queries across machines, then combining, reproduces the part."""
    from src.stage2_search import combine_shards
    fwd = list(_forward_enabled(cfg))
    run(cfg, "test", "full", retrievers=fwd)
    whole = {(rid, c): _part(cfg, "test", rid, c) for rid in fwd for c in ("us", "france")}
    shutil.rmtree(search_dir(cfg, "test"))
    for i in range(3):                      # three "machines"
        run(cfg, "test", "full", retrievers=fwd, shard=(i, 3))
    assert not part_path(cfg, "test", fwd[0], "us").exists()   # nothing final yet
    combine_shards(cfg, "test")
    for key, frame in whole.items():
        assert _part(cfg, "test", *key).equals(frame), key


def test_incomplete_shard_set_is_not_combined(cfg):
    from src.stage2_search import combine_shards
    run(cfg, "test", "full", retrievers=["R1"], shard=(0, 2))
    status = combine_shards(cfg, "test")
    assert all(v.startswith("incomplete") for v in status.values()), status
    assert not part_path(cfg, "test", "R1", "us").exists()


def test_shard_refuses_reverse_retriever(cfg):
    with pytest.raises(ValueError, match="forward"):
        run(cfg, "test", "full", shard=(0, 2))


def test_blocked_topk_matches_unblocked_kernel(monkeypatch):
    """Searching the pool in column blocks must return the same top-k cosines per query."""
    from src import stage2_search as s2
    rng = np.random.default_rng(0)
    pool = sp.random(500, 40, density=0.15, format="csr", dtype=np.float32, random_state=rng)
    queries = sp.random(30, 40, density=0.2, format="csr", dtype=np.float32, random_state=rng)
    pool.data[:] = rng.random(pool.nnz, dtype=np.float32)   # continuous values: no ties
    pool_t = s2.pool_matrix_t(pool)
    want = s2.topk_t(queries, pool_t, 7, 1)
    monkeypatch.setattr(s2, "POOL_BLOCK_COLS", 64)           # 8 blocks, last one partial
    got = s2.topk_t(queries, pool_t, 7, 1)
    for w, g in zip(want, got):
        np.testing.assert_allclose(g, w, rtol=1e-6)


def test_blocked_topk_with_k_larger_than_a_block(monkeypatch):
    """k may exceed a block's width; each block then returns everything it has."""
    from src import stage2_search as s2
    rng = np.random.default_rng(1)
    pool = sp.random(50, 20, density=0.3, format="csr", dtype=np.float32, random_state=rng)
    pool.data[:] = rng.random(pool.nnz, dtype=np.float32)
    queries = sp.random(5, 20, density=0.4, format="csr", dtype=np.float32, random_state=rng)
    pool_t = s2.pool_matrix_t(pool)
    want = s2.topk_t(queries, pool_t, 30, 1)
    monkeypatch.setattr(s2, "POOL_BLOCK_COLS", 8)
    got = s2.topk_t(queries, pool_t, 30, 1)
    for w, g in zip(want, got):
        np.testing.assert_allclose(g, w, rtol=1e-6)


def test_r5_finds_a_script_mismatched_name(cfg):
    """R5 retrieves on the name skeleton, so a Devanagari S2 name reaches its Latin S1."""
    # The shipped max_df (0.05) prunes every word of a 14-record fixture.
    cfg = load_config("cfg.yaml", ["stage2_skel.max_df=1.0", "stage2_skel.k=20"])
    adir = Path(cfg.paths.artifacts) / "train"
    norm = pl.read_parquet(adir / "norm.parquet")
    extra = pl.DataFrame([("S2-9", 2, "us", "\u0936\u0930\u094d\u092e\u093e \u091f\u094d\u0930\u0947\u0921\u0930\u094d\u0938",
                           "12 mg rd", "clear", "\u0936\u0930\u094d\u092e\u093e \u091f\u094d\u0930\u0947\u0921\u0930\u094d\u0938"),
                          ("S1-9", 1, "us", "sharma traders", "44 other st", "clear", "sharma traders")],
                         orient="row", schema=norm.schema)
    pl.concat([norm, extra]).write_parquet(adir / "norm.parquet")
    split = pl.read_parquet(adir / "split.parquet")
    if "S1-9" not in split["entity_id"].to_list():
        pl.concat([split, split.head(1).with_columns(entity_id=pl.lit("S1-9"))]).write_parquet(
            adir / "split.parquet")
    run(cfg, "train", "full")
    r5 = pl.read_parquet(part_path(cfg, "train", "R5", "us"))
    hit = r5.filter(pl.col("s1_id") == "S1-9")
    assert "S2-9" in hit["cand_id"].to_list()
    assert hit["rank"].min() == 1


def test_r5_is_skipped_when_k_is_zero(cfg):
    cfg = load_config("cfg.yaml", ["stage2_skel.k=0"])
    metrics = run(cfg, "train", "full")
    for per in metrics["countries"].values():
        assert per["retrievers"]["R5"] == {"skipped": "k<=0"}
    assert not (search_dir(cfg, "train") / "R5").exists()
