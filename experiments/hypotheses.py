"""One function per hypothesis: frame -> (frame, features, model_kwargs, decide)."""
from __future__ import annotations

from src.stage3_model import FEATURES

BASE = list(FEATURES)


def baseline(f):
    return f, BASE, {}, None


def _skeleton_feats(f):
    """Name similarity on the script-independent consonant skeleton (H1)."""
    import numpy as np
    import polars as pl
    from rapidfuzz import fuzz, process

    from src.translit import skeleton
    norm = (pl.scan_parquet("artifacts/train/norm.parquet")
            .select("entity_id", "name_norm", "name_core")
            .join(f.select(pl.concat_list("s1_id", "cand_id").alias("id")).explode("id")
                  .unique().rename({"id": "entity_id"}).lazy(), on="entity_id", how="semi")
            .collect())
    sk = norm.with_columns(
        pl.col("name_norm").map_elements(skeleton, return_dtype=pl.String).alias("sk"),
        pl.col("name_core").map_elements(skeleton, return_dtype=pl.String).alias("skc"),
        pl.col("name_norm").str.contains(r"[^\x00-\x7f]").cast(pl.Int8).alias("nl"))
    g = f
    for side, key in (("a", "s1_id"), ("b", "cand_id")):
        g = g.join(sk.select(pl.col("entity_id").alias(key), pl.col("sk").alias(f"sk_{side}"),
                             pl.col("skc").alias(f"skc_{side}"), pl.col("nl").alias(f"nl_{side}")),
                   on=key, how="left")

    def cp(a, b, scorer):
        return np.asarray(process.cpdist(g[a].fill_null("").to_list(), g[b].fill_null("").to_list(),
                                         scorer=scorer, workers=-1), dtype=np.float32) / 100

    return g.with_columns(
        pl.Series("sk_tsr", cp("sk_a", "sk_b", fuzz.token_set_ratio)),
        pl.Series("sk_ratio", cp("sk_a", "sk_b", fuzz.ratio)),
        pl.Series("sk_partial", cp("sk_a", "sk_b", fuzz.partial_ratio)),
        pl.Series("skc_tsr", cp("skc_a", "skc_b", fuzz.token_set_ratio)),
        (pl.col("nl_a").fill_null(0) + pl.col("nl_b").fill_null(0)).alias("script_mix"),
    ).drop("sk_a", "sk_b", "skc_a", "skc_b", "nl_a", "nl_b")


H1_FEATS = ["sk_tsr", "sk_ratio", "sk_partial", "skc_tsr", "script_mix"]


def h1_translit(f):
    return _skeleton_feats(f), BASE + H1_FEATS, {}, None


def _h1_cached(f):
    """H1 features, computed once and cached (the skeleton map_elements is slow)."""
    from pathlib import Path

    import polars as pl
    p = Path("artifacts/train/exp_h1.parquet")
    if not p.exists():
        _skeleton_feats(f).select("s1_id", "cand_id", *H1_FEATS).write_parquet(p)
    return f.join(pl.read_parquet(p), on=["s1_id", "cand_id"], how="left")


INC_H1 = BASE + H1_FEATS


def _addr_feats(f):
    """H2: address number agreement + address skeleton similarity."""
    import re
    from pathlib import Path

    import numpy as np
    import polars as pl
    from rapidfuzz import fuzz, process

    from src.translit import skeleton, transliterate
    p = Path("artifacts/train/exp_h2.parquet")
    if p.exists():
        return f.join(pl.read_parquet(p), on=["s1_id", "cand_id"], how="left")
    ids = (f.select(pl.concat_list("s1_id", "cand_id").alias("id")).explode("id")
           .unique().rename({"id": "entity_id"}))
    norm = (pl.scan_parquet("artifacts/train/norm.parquet").select("entity_id", "address_norm")
            .join(ids.lazy(), on="entity_id", how="semi").collect())
    num_re = re.compile(r"\d+[a-z]?")
    addr = norm["address_norm"].fill_null("").to_list()
    nums = [num_re.findall(transliterate(a).lower()) for a in addr]
    table = norm.with_columns(
        pl.Series("askel", [skeleton(a) for a in addr]),
        pl.Series("nums", nums, dtype=pl.List(pl.String)))
    g = f.select("s1_id", "cand_id")
    for side, key in (("a", "s1_id"), ("b", "cand_id")):
        g = g.join(table.select(pl.col("entity_id").alias(key), pl.col("askel").alias(f"askel_{side}"),
                                pl.col("nums").alias(f"nums_{side}")), on=key, how="left")
    na, nb = g["nums_a"].to_list(), g["nums_b"].to_list()
    n = len(na)
    match = np.zeros(n, np.float32); conflict = np.zeros(n, np.float32)
    overlap = np.full(n, -1.0, np.float32); first_eq = np.full(n, -1.0, np.float32)
    strip0 = lambda x: x.lstrip("0") or "0"   # "0019" and "19" are one number
    for i, (x, y) in enumerate(zip(na, nb)):
        if not x or not y:
            continue
        sx, sy = {strip0(v) for v in x}, {strip0(v) for v in y}
        inter = len(sx & sy)
        match[i] = inter
        conflict[i] = min(len(sx), len(sy)) - inter
        overlap[i] = inter / min(len(sx), len(sy))
        first_eq[i] = float(strip0(x[0]) == strip0(y[0]))
    askel_tsr = np.asarray(process.cpdist(g["askel_a"].fill_null("").to_list(),
                                          g["askel_b"].fill_null("").to_list(),
                                          scorer=fuzz.token_set_ratio, workers=-1),
                           dtype=np.float32) / 100
    out = g.select("s1_id", "cand_id").with_columns(
        pl.Series("num_match", match), pl.Series("num_conflict", conflict),
        pl.Series("num_overlap", overlap), pl.Series("num_first_eq", first_eq),
        pl.Series("askel_tsr", askel_tsr))
    out.write_parquet(p)
    return f.join(out, on=["s1_id", "cand_id"], how="left")


H2_FEATS = ["num_match", "num_conflict", "num_overlap", "num_first_eq", "askel_tsr"]


def h2_address_numbers(f):
    return _addr_feats(_h1_cached(f)), INC_H1 + H2_FEATS, {}, None


def _expected_f_decide(scored, truth_b, b_ids, cfg, cs=(0.0, 0.25, 0.5, 1.0, 2.0),
                       temps=(0.8, 1.0, 1.25)):
    """H3: per-entity top-k maximizing expected F0.5 over calibrated probabilities."""
    import numpy as np
    import polars as pl

    from src.metrics import macro_f05
    own = (scored.sort(["cand_id", "score", "s1_id"], descending=[False, True, False])
           .unique(subset="cand_id", keep="first"))
    g = (own.sort(["s1_id", "score"], descending=[False, True])
         .group_by("s1_id", maintain_order=True).agg("cand_id", "score"))
    groups = [(q, c, np.asarray(s)) for q, c, s in g.iter_rows()]
    truth_full = {q: truth_b.get(q, set()) for q in b_ids}
    best = None
    for temp in temps:
        for c in cs:
            pred = {}
            for q, cands, s in groups:
                # Temperature on the logit: >1 sharpens, <1 flattens.
                lg = np.log(np.clip(s, 1e-9, 1 - 1e-9) / np.clip(1 - s, 1e-9, 1))
                p = 1 / (1 + np.exp(-lg * temp))
                t_hat = p.sum() + c
                ks = np.arange(1, len(p) + 1)
                ef = 1.25 * np.cumsum(p) / (0.25 * t_hat + ks)
                e0 = float(np.prod(1 - p)) if c == 0 else float(np.prod(1 - p)) * np.exp(-c)
                k = int(np.argmax(ef)) + 1
                pred[q] = set(cands[:k]) if ef[k - 1] > e0 else set()
            f = macro_f05({q: pred.get(q, set()) for q in b_ids}, truth_full)
            if best is None or f > best["macro_f05"]:
                best = {"rule": "EF", "t1": temp, "t2": c, "alpha": None, "macro_f05": f}
    return best["macro_f05"], best


def h3_expected_f(f):
    frame, feats, kw, _ = h2_address_numbers(f)
    return frame, feats, kw, _expected_f_decide



INC_H2 = INC_H1 + H2_FEATS


def incumbent(f):
    """The adopted stack so far."""
    return _addr_feats(_h1_cached(f)), INC_H2, {}, None


def h4_capacity(f):
    frame, feats, _, _ = incumbent(f)
    return frame, feats, {"learning_rate": 0.05, "max_leaf_nodes": 127, "max_iter": 3000,
                          "min_samples_leaf": 20}, None


def _idf_feats(f, col="name_norm", prefix=""):
    """H5/H6: IDF-weighted skeleton-token agreement on `col`."""
    import math
    from collections import Counter
    from pathlib import Path

    import numpy as np
    import polars as pl
    from rapidfuzz import fuzz

    from src.translit import skeleton
    p = Path(f"artifacts/train/exp_idf_{col}.parquet")
    if p.exists():
        return f.join(pl.read_parquet(p), on=["s1_id", "cand_id"], how="left")
    ids = (f.select(pl.concat_list("s1_id", "cand_id").alias("id")).explode("id")
           .unique().rename({"id": "entity_id"}))
    norm = (pl.scan_parquet("artifacts/train/norm.parquet").select("entity_id", col)
            .join(ids.lazy(), on="entity_id", how="semi").collect())
    toks = {e: tuple(dict.fromkeys(skeleton(n).split()))
            for e, n in zip(norm["entity_id"].to_list(), norm[col].fill_null("").to_list())}
    df = Counter(t for ts in toks.values() for t in ts)
    n_docs = len(toks)
    idf = {t: math.log(n_docs / c) for t, c in df.items()}
    g = f.select("s1_id", "cand_id")
    A, B = g["s1_id"].to_list(), g["cand_id"].to_list()
    n = len(A)
    wj = np.full(n, -1.0, np.float32); ua = np.zeros(n, np.float32); ub = np.zeros(n, np.float32)
    ca = np.zeros(n, np.float32); cb = np.zeros(n, np.float32)
    for i, (a, b) in enumerate(zip(A, B)):
        ta, tb = toks.get(a, ()), toks.get(b, ())
        if not ta or not tb:
            continue
        ma = [any(x == y or (len(x) > 2 and fuzz.ratio(x, y) >= 80) for y in tb) for x in ta]
        mb = [any(x == y or (len(x) > 2 and fuzz.ratio(x, y) >= 80) for x in ta) for y in tb]
        wa = [idf[x] for x in ta]; wb = [idf[y] for y in tb]
        matched = sum(w for w, m in zip(wa, ma) if m) + sum(w for w, m in zip(wb, mb) if m)
        wj[i] = matched / (sum(wa) + sum(wb))
        ua[i] = max([w for w, m in zip(wa, ma) if not m], default=0.0)
        ub[i] = max([w for w, m in zip(wb, mb) if not m], default=0.0)
        ca[i] = ma.count(False); cb[i] = mb.count(False)
    out = g.with_columns(pl.Series(prefix + "idf_jacc", wj), pl.Series(prefix + "unm_idf_a", ua),
                         pl.Series(prefix + "unm_idf_b", ub), pl.Series(prefix + "unm_n_a", ca),
                         pl.Series(prefix + "unm_n_b", cb))
    out.write_parquet(p)
    return f.join(out, on=["s1_id", "cand_id"], how="left")


H5_FEATS = ["idf_jacc", "unm_idf_a", "unm_idf_b", "unm_n_a", "unm_n_b"]


def h5_idf_tokens(f):
    frame, feats, _, _ = incumbent(f)
    return _idf_feats(frame), feats + H5_FEATS, {}, None


INC_H5 = INC_H2 + H5_FEATS
H6_FEATS = ["a_" + x for x in H5_FEATS]


def incumbent_h5(f):
    frame, _, _, _ = incumbent(f)
    return _idf_feats(frame), INC_H5, {}, None


def h6_addr_idf(f):
    frame, feats, _, _ = incumbent_h5(f)
    return _idf_feats(frame, "address_norm", "a_"), feats + H6_FEATS, {}, None
