"""Layer-by-layer evaluation: what each layer of the pipeline gets right, and what it loses.

Every stage has a single job, and each is judged by the invariant that job has to hold,
not by the end score alone. A low final F0.5 can come from any layer; this module says
which one.

    L0 ingest     every row read, ids unique and correctly prefixed, every labeled match
                  id exists in the pool.
    L1 normalize  the COUNTRY BLOCK is safe: the two records of a true pair must land in
                  the same normalized country, because every retriever searches inside
                  one country. A pair split across two countries is unreachable by
                  construction, so this is the ceiling the blocking puts on recall.
                  Also: names that normalized to an empty core.
    L2 retrieval  per-retriever and union recall of true pairs, per country, over the
                  val entities Stage 2 actually searched.
    L2m merge     what the K_total cap costs relative to the retriever union, recall@k,
                  candidates per S1, the reduction ratio, and the ORACLE F0.5: the score
                  a perfect decision over these candidates would reach.
    L3 model      out-of-sample ROC AUC / average precision of the pair classifier and
                  its calibration, on the half of val it was not fitted on.
    L4 decision   macro F0.5 of the tuned rule on that same half, the gap to the oracle,
                  and every lost pair attributed to retrieval or to the decision.
    L5 submission the test files are valid (one row per S1, S2/S3 ids only, no dupes,
                  matches a subset of candidates) and every country was searched.

Train layers read labels, so they run on the train split's val entities only; L5 runs
on test and needs no labels. Error samples with raw text land in
reports/layers/debug/ so a failing layer can be read, not just counted.

    python -m src.run --evaluate                 # every layer
    python -m src.run --evaluate --layers L1,L4  # a subset
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import polars as pl

from src.io_utils import step, write_gates, write_json
from src.metrics import f05_breakdown

LAYERS = ("L0", "L1", "L2", "L2m", "L3", "L4", "L5")
REPORT_DIR = Path("reports/layers")
DEBUG_DIR = REPORT_DIR / "debug"


# --------------------------------------------------------------------------- helpers

def _adir(cfg, split: str) -> Path:
    return Path(cfg.paths.artifacts) / split


def _pct(x: float) -> str:
    return f"{100.0 * x:.4f}%"


def _row(gate: str, threshold: str, measured: str, status: str) -> dict:
    return {"gate": gate, "threshold": threshold, "measured": measured, "status": status}


def _skip(layer: str, why: str) -> tuple[list[dict], dict]:
    """A layer whose inputs do not exist yet. WARN, never PASS: nothing was checked."""
    return [_row(f"{layer} inputs", "inputs present", why, "WARN")], {"skipped": why}


def _raw_text(cfg, split: str) -> pl.LazyFrame:
    """entity_id -> raw name/address/country across all three sources, for debug rows."""
    return pl.concat([pl.scan_parquet(_adir(cfg, split) / f"raw_s{s}.parquet")
                      .select("entity_id", "name_raw", "address_raw", "country_raw")
                      for s in (1, 2, 3)])


def _with_text(pairs: pl.DataFrame, cfg, split: str,
               left: str = "s1_id", right: str = "cand_id") -> pl.DataFrame:
    """Attach raw text of both sides of each pair, so a debug row reads on its own."""
    if pairs.is_empty():
        return pairs
    ids = pl.concat([pairs.get_column(left), pairs.get_column(right)]).unique()
    text = (_raw_text(cfg, split).filter(pl.col("entity_id").is_in(ids.implode()))
            .collect())
    out = pairs
    for key, tag in ((left, "s1"), (right, "match")):
        out = out.join(text.rename({"entity_id": key, "name_raw": f"{tag}_name",
                                    "address_raw": f"{tag}_address",
                                    "country_raw": f"{tag}_country_raw"}),
                       on=key, how="left")
    return out


def _write_debug(frame: pl.DataFrame, name: str, n: int) -> str:
    DEBUG_DIR.mkdir(parents=True, exist_ok=True)
    path = DEBUG_DIR / f"{name}.tsv"
    frame.head(n).write_csv(path, separator="\t")
    return str(path)


def _searched_val(cfg) -> tuple[list[str], pl.DataFrame, pl.DataFrame] | None:
    """Val entities Stage 2 searched on train, their truth links and their country.

    Same entity set Stage 3 trains and tunes on (`_train_ids`), so every train layer is
    measured over one population and the layers' numbers can be chained.
    """
    from src.stage3_model import _train_ids
    try:
        ids, _truth, _countries = _train_ids(cfg, "full")
    except FileNotFoundError:
        return None
    id_set = pl.Series(ids).implode()
    truth = (pl.scan_parquet(_adir(cfg, "train") / "gt_links.parquet")
             .filter(pl.col("s1_id").is_in(id_set))
             .select("s1_id", pl.col("match_id").alias("cand_id")).collect())
    country = (pl.scan_parquet(_adir(cfg, "train") / "norm.parquet")
               .filter(pl.col("entity_id").is_in(id_set))
               .select(pl.col("entity_id").alias("s1_id"), "country").collect())
    return ids, truth, country


def _recall_by_country(truth: pl.DataFrame, found: pl.LazyFrame | pl.DataFrame,
                       country: pl.DataFrame) -> tuple[float, dict]:
    """Share of truth pairs present in `found`, overall and per S1 country."""
    hit = (truth.lazy().join(found.lazy().select("s1_id", "cand_id").unique()
                             .with_columns(pl.lit(True).alias("_hit")),
                             on=["s1_id", "cand_id"], how="left")
           .with_columns(pl.col("_hit").fill_null(False))
           .join(country.lazy(), on="s1_id", how="left").collect())
    overall = float(hit.get_column("_hit").mean()) if hit.height else 0.0
    per = (hit.group_by("country").agg(pl.col("_hit").mean().alias("r"), pl.len().alias("n"))
           .sort("country"))
    return overall, {c: {"recall": round(float(r), 4), "truth_pairs": int(n)}
                     for c, r, n in per.iter_rows()}


def _truth_dict(truth: pl.DataFrame) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for a, b in zip(truth.get_column("s1_id").to_list(), truth.get_column("cand_id").to_list()):
        out.setdefault(a, set()).add(b)
    return out


def _f05_over(ids: list[str], pred: dict[str, set[str]],
              truth: dict[str, set[str]]) -> dict:
    singles = [q for q in ids if not truth.get(q)]
    return f05_breakdown({q: pred.get(q, set()) for q in ids},
                         {q: truth.get(q, set()) for q in ids}, singles)


# --------------------------------------------------------------------------- L0

def layer_l0(cfg) -> tuple[list[dict], dict]:
    rows: list[dict] = []
    metrics: dict = {}
    tol = int(cfg.gates.g0_1_tolerance)
    for split in ("train", "test"):
        adir = _adir(cfg, split)
        if not (adir / "raw_s1.parquet").exists():
            rows.append(_row(f"L0 {split} ingest", "raw parquet present",
                             "missing: run --stage 0", "WARN"))
            continue
        expected = getattr(cfg.ingest.expected_rows, split)
        for s in (1, 2, 3):
            lf = pl.scan_parquet(adir / f"raw_s{s}.parquet")
            st = lf.select(pl.len().alias("n"), pl.col("entity_id").n_unique().alias("u"),
                           pl.col("entity_id").str.starts_with(f"S{s}-").all().alias("p")
                           ).collect()
            n, u, ok_prefix = int(st.item(0, "n")), int(st.item(0, "u")), bool(st.item(0, "p"))
            exp = int(getattr(expected, f"source{s}"))
            metrics[f"{split}_source{s}"] = {"rows": n, "expected": exp, "unique": u}
            ok = abs(n - exp) <= tol and u == n and ok_prefix
            rows.append(_row(f"L0 {split}/source{s}",
                             f"rows within {tol} of {exp:,}, ids unique, prefix S{s}-",
                             f"rows={n:,} unique={u:,} prefix_ok={ok_prefix}",
                             "PASS" if ok else "FAIL"))
    links = _adir(cfg, "train") / "gt_links.parquet"
    if links.exists():
        pool = pl.concat([pl.scan_parquet(_adir(cfg, "train") / f"raw_s{s}.parquet")
                          .select("entity_id") for s in (2, 3)])
        dangling = (pl.scan_parquet(links).select("match_id")
                    .join(pool, left_on="match_id", right_on="entity_id", how="anti")
                    .select(pl.len()).collect().item())
        rows.append(_row("L0 train ground truth", "every match id exists in S2/S3",
                         f"{dangling:,} dangling match ids",
                         "PASS" if dangling == 0 else "FAIL"))
        metrics["dangling_match_ids"] = int(dangling)
    return rows, metrics


# --------------------------------------------------------------------------- L1

def layer_l1(cfg) -> tuple[list[dict], dict]:
    """The country block: no true pair may be split across two normalized countries."""
    rows: list[dict] = []
    metrics: dict = {}
    ev = cfg.evaluate
    tdir = _adir(cfg, "train")
    if not (tdir / "norm.parquet").exists():
        return _skip("L1", "train norm.parquet missing: run --stage 1 --split train")

    norm = pl.scan_parquet(tdir / "norm.parquet").select("entity_id", "country")
    pairs = (pl.scan_parquet(tdir / "gt_links.parquet")
             .join(norm.rename({"entity_id": "s1_id", "country": "s1_country"}),
                   on="s1_id", how="left")
             .join(norm.rename({"entity_id": "match_id", "country": "match_country"}),
                   on="match_id", how="left"))
    split_pairs = pairs.filter(pl.col("s1_country").fill_null("__missing__")
                               != pl.col("match_country").fill_null("__missing__"))
    n_pairs = int(pairs.select(pl.len()).collect().item())
    bad = split_pairs.collect()
    same = 1.0 - bad.height / n_pairs if n_pairs else 0.0
    metrics["country_block"] = {"true_pairs": n_pairs, "split_across_countries": bad.height,
                                "same_country_share": same}
    rows.append(_row("L1 country block (train true pairs)",
                     f">= {_pct(float(ev.country_block_min_share))} of true pairs in one country",
                     f"{_pct(same)} ({bad.height:,} of {n_pairs:,} pairs split)",
                     "PASS" if same >= float(ev.country_block_min_share) else "FAIL"))
    if bad.height:
        metrics["country_block"]["debug"] = _write_debug(
            _with_text(bad.rename({"match_id": "cand_id"}), cfg, "train"),
            "L1_country_split_pairs", int(ev.n_debug_rows))

    # Entities whose country differs from every pool record of that country cannot be
    # searched at all: report S1 per country that has no pool records in its country.
    per_split: dict = {}
    for split in ("train", "test"):
        path = _adir(cfg, split) / "norm.parquet"
        if not path.exists():
            continue
        by = (pl.scan_parquet(path)
              .group_by("country")
              .agg((pl.col("source") == 1).sum().alias("s1"),
                   (pl.col("source") != 1).sum().alias("pool"),
                   (pl.col("name_core").fill_null("") == "").mean().alias("empty_core"))
              .sort("country").collect())
        per_split[split] = {c: {"s1": int(a), "pool": int(b), "empty_core_share": round(float(e), 5)}
                            for c, a, b, e in by.iter_rows()}
        orphan = int(by.filter(pl.col("pool") == 0).get_column("s1").sum())
        rows.append(_row(f"L1 {split} S1 with an empty country pool",
                         "0 (an S1 whose country has no S2/S3 records can match nothing)",
                         f"{orphan:,}", "PASS" if orphan == 0 else "WARN"))
        empty = float((by.get_column("empty_core") * by.get_column("s1").cast(pl.Float64)
                       + 0).sum() / max(by.get_column("s1").sum(), 1))
        lim = float(cfg.gates.g1_2_max_empty_core_share)
        rows.append(_row(f"L1 {split} empty name_core", f"below {_pct(lim)}",
                         _pct(empty), "PASS" if empty < lim else "WARN"))
    metrics["countries"] = per_split
    if "train" in per_split and "test" in per_split:
        unseen = sorted(set(per_split["test"]) - set(per_split["train"]))
        metrics["test_only_countries"] = unseen
        rows.append(_row("L1 open-set countries", "test-only countries still normalized",
                         f"test-only: {unseen or 'none'}", "PASS"))
    return rows, metrics


# --------------------------------------------------------------------------- L2 / L2m

def layer_l2(cfg, sv) -> tuple[list[dict], dict]:
    from src.stage2_search import RETRIEVERS, search_dir
    if sv is None:
        return _skip("L2", "no train search parts: run --stage 2 --split train")
    ids, truth, country = sv
    rows: list[dict] = []
    metrics: dict = {"n_entities": len(ids), "n_truth_pairs": truth.height, "retrievers": {}}
    found_all = []
    for rid in RETRIEVERS:
        parts = sorted(str(p) for p in (search_dir(cfg, "train") / rid).rglob("part.parquet"))
        if not parts:
            metrics["retrievers"][rid] = "not run on train"
            continue
        found = pl.scan_parquet(parts).select("s1_id", "cand_id")
        found_all.append(found)
        r, per = _recall_by_country(truth, found, country)
        metrics["retrievers"][rid] = {"recall": round(r, 4), "by_country": per}
        rows.append(_row(f"L2 {rid} recall alone", "report only", f"{r:.4f}", "PASS"))
    if not found_all:
        return _skip("L2", "no train search parts: run --stage 2 --split train")
    union = pl.concat(found_all).unique()
    r, per = _recall_by_country(truth, union, country)
    metrics["union"] = {"recall": round(r, 4), "by_country": per}
    by_c = ", ".join(f"{c}={v['recall']}" for c, v in per.items())
    status = ("PASS" if r >= cfg.gates.g2_2_recall_pass
              else "WARN" if r >= cfg.gates.g2_2_recall_warn else "FAIL")
    rows.append(_row("L2 union recall (before cap)",
                     f"PASS >= {cfg.gates.g2_2_recall_pass}, WARN >= {cfg.gates.g2_2_recall_warn}",
                     f"{r:.4f} over {truth.height:,} true pairs of {len(ids):,} searched "
                     f"val S1 ({by_c})",
                     status))
    metrics["_union"] = union
    return rows, metrics


def layer_l2m(cfg, sv, union: pl.LazyFrame | None) -> tuple[list[dict], dict]:
    from src.stage2_merge import candidates_dir
    cdir = candidates_dir(cfg, "train")
    if sv is None or not cdir.exists():
        return _skip("L2m", "no train candidates: run --stage 2m --split train")
    ids, truth, country = sv
    ev = cfg.evaluate
    rows: list[dict] = []
    id_set = pl.Series(ids).implode()
    cands = (pl.scan_parquet(cdir / "**/*.parquet")
             .filter(pl.col("s1_id").is_in(id_set))
             .select("s1_id", "cand_id", "country", "final_rank").collect())
    r, per = _recall_by_country(truth, cands, country)
    metrics: dict = {"recall": round(r, 4), "by_country": per,
                     "recall_at_k": {str(k): round(_recall_by_country(
                         truth, cands.filter(pl.col("final_rank") <= k), country)[0], 4)
                         for k in (1, 5, 10, 25, 50, 100)}}
    if union is not None:
        loss = _recall_by_country(truth, union, country)[0] - r
        metrics["cap_loss"] = round(loss, 4)
        rows.append(_row("L2m K_total cap loss", f"<= {ev.cap_loss_warn} recall vs union",
                         f"{loss:.4f}", "PASS" if loss <= float(ev.cap_loss_warn) else "WARN"))
    rows.append(_row("L2m candidate recall (after cap)", "report only; ceiling for L3-L4",
                     f"{r:.4f}  recall@k: {metrics['recall_at_k']}", "PASS"))

    per_s1 = cands.group_by("s1_id").agg(pl.len().alias("n"))
    mean_n = float(per_s1.get_column("n").mean() or 0.0)
    max_n = int(per_s1.get_column("n").max() or 0)
    ok = mean_n <= cfg.stage2.k_total and max_n <= cfg.stage2.hard_cap
    rows.append(_row("L2m candidates per S1",
                     f"mean <= {cfg.stage2.k_total}, max <= {cfg.stage2.hard_cap}",
                     f"mean={mean_n:.1f} max={max_n}", "PASS" if ok else "FAIL"))
    # Reduction ratio: candidate pairs kept over all same-country S1 x pool pairs.
    pools = (pl.scan_parquet(_adir(cfg, "train") / "norm.parquet")
             .filter(pl.col("source") != 1).group_by("country").agg(pl.len().alias("pool"))
             .collect())
    rr = (cands.group_by("country").agg(pl.len().alias("pairs"),
                                        pl.col("s1_id").n_unique().alias("s1"))
          .join(pools, on="country", how="left")
          .with_columns((1 - pl.col("pairs") / (pl.col("s1") * pl.col("pool"))).alias("rr")))
    metrics["reduction_ratio"] = {c: float(v) for c, v in
                                  zip(rr.get_column("country"), rr.get_column("rr"))}

    # Oracle: keep exactly the true candidates. A perfect L3+L4 cannot beat this.
    truth_d = _truth_dict(truth)
    cand_true = cands.join(truth, on=["s1_id", "cand_id"], how="semi")
    oracle = _f05_over(ids, _truth_dict(cand_true), truth_d)
    metrics["oracle_f05"] = oracle["macro_f05"]
    rows.append(_row("L2m oracle macro F0.5", "report only; best any decision could do",
                     f"{oracle['macro_f05']:.4f}", "PASS"))

    missed = (truth.join(cands.select("s1_id", "cand_id"), on=["s1_id", "cand_id"],
                         how="anti").join(country, on="s1_id", how="left"))
    metrics["n_retrieval_misses"] = missed.height
    if missed.height:
        metrics["debug"] = _write_debug(_with_text(missed, cfg, "train"),
                                        "L2m_retrieval_misses", int(ev.n_debug_rows))
    return rows, metrics


# --------------------------------------------------------------------------- L3 / L4

def _val_scores(cfg) -> pl.DataFrame | None:
    from src.stage3_model import val_scores_path
    p = val_scores_path(cfg)
    return pl.read_parquet(p) if p.exists() else None


def layer_l3(cfg) -> tuple[list[dict], dict]:
    from sklearn.metrics import average_precision_score, roc_auc_score
    vs = _val_scores(cfg)
    if vs is None:
        return _skip("L3", "no out-of-sample scores: run --stage 3 --split train")
    y = vs.get_column("y").to_numpy()
    s = vs.get_column("score").to_numpy()
    if len(np.unique(y)) < 2:
        return _skip("L3", "val scores hold a single class; nothing to rank")
    auc, ap = float(roc_auc_score(y, s)), float(average_precision_score(y, s))
    bins = np.clip((s * 10).astype(int), 0, 9)
    calib = {f"{b / 10:.1f}-{(b + 1) / 10:.1f}": {
                 "n": int((bins == b).sum()),
                 "mean_score": round(float(s[bins == b].mean()), 4),
                 "positive_rate": round(float(y[bins == b].mean()), 4)}
             for b in range(10) if (bins == b).any()}
    rows = [_row("L3 pair classifier ROC AUC (out of sample)",
                 f">= {cfg.evaluate.model_min_auc}", f"AUC={auc:.4f} AP={ap:.4f} "
                 f"over {len(y):,} pairs", "PASS" if auc >= float(cfg.evaluate.model_min_auc)
                 else "WARN")]
    return rows, {"auc": auc, "average_precision": ap, "n_pairs": int(len(y)),
                  "n_pos": int(y.sum()), "calibration": calib}


def layer_l4(cfg, sv) -> tuple[list[dict], dict]:
    import json

    from src.stage2b_baseline import _apply_best
    from src.stage3_model import _half, best_path
    vs = _val_scores(cfg)
    if vs is None or sv is None or not best_path(cfg).exists():
        return _skip("L4", "no val scores or tuned rule: run --stage 3 --split train")
    ids, truth, country = sv
    best = json.loads(best_path(cfg).read_text())
    ids_s = pl.Series(ids)
    ids_b = ids_s.filter(pl.Series(_half(ids_s, int(cfg.seed)) == 1)).to_list()
    truth_d = _truth_dict(truth)
    pred = _apply_best(vs.select("s1_id", "cand_id", "score"), best)
    bd = _f05_over(ids_b, pred, truth_d)
    baseline = bd["n_singletons"] / max(bd["n_entities"], 1)

    cand_true = vs.filter(pl.col("y") == 1)
    oracle = _f05_over(ids_b, _truth_dict(cand_true.select("s1_id", "cand_id")), truth_d)
    rows = [_row("L4 macro F0.5 (val half B, out of sample)",
                 "clearly above predicting nothing",
                 f"{bd['macro_f05']:.4f} vs all-empty {baseline:.4f}; "
                 f"precision={bd['pair_precision']:.3f} recall={bd['pair_recall']:.3f}",
                 "PASS" if bd["macro_f05"] > baseline + 0.05 else "FAIL"),
            _row("L4 decision gap to oracle", "report only",
                 f"oracle={oracle['macro_f05']:.4f} actual={bd['macro_f05']:.4f} "
                 f"gap={oracle['macro_f05'] - bd['macro_f05']:.4f}", "PASS")]

    # Attribute every error: a wrong merge, a match the model saw and rejected, or a
    # match retrieval never offered it.
    pred_df = pl.DataFrame([(q, c) for q, cs in pred.items() for c in cs],
                           schema=["s1_id", "cand_id"], orient="row")
    truth_b = truth.filter(pl.col("s1_id").is_in(pl.Series(ids_b).implode()))
    scored = vs.select("s1_id", "cand_id", "score")
    fp = (pred_df.join(truth_b, on=["s1_id", "cand_id"], how="anti")
          .join(scored, on=["s1_id", "cand_id"], how="left").sort("score", descending=True))
    fn = truth_b.join(pred_df, on=["s1_id", "cand_id"], how="anti")
    fn_decision = (fn.join(scored, on=["s1_id", "cand_id"], how="inner")
                   .sort("score", descending=True))
    fn_retrieval = fn.join(scored, on=["s1_id", "cand_id"], how="anti")
    per_country = {}
    cmap = dict(zip(country.get_column("s1_id").to_list(), country.get_column("country").to_list()))
    for c in sorted(set(cmap.get(q, "") for q in ids_b)):
        sub = [q for q in ids_b if cmap.get(q, "") == c]
        per_country[c] = round(_f05_over(sub, pred, truth_d)["macro_f05"], 4)
    n = int(cfg.evaluate.n_debug_rows)
    metrics = {"best_rule": best, "breakdown": bd, "all_empty_baseline": baseline,
               "oracle_f05": oracle["macro_f05"], "by_country": per_country,
               "errors": {"false_positive_pairs": fp.height,
                          "missed_but_scored (decision)": fn_decision.height,
                          "missed_never_retrieved (retrieval)": fn_retrieval.height},
               "debug": {
                   "false_positives": _write_debug(_with_text(fp, cfg, "train"),
                                                   "L4_false_positives", n),
                   "decision_misses": _write_debug(_with_text(fn_decision, cfg, "train"),
                                                   "L4_decision_misses", n)}}
    rows.append(_row("L4 error attribution", "report only",
                     f"wrong merges={fp.height:,}, decision misses={fn_decision.height:,}, "
                     f"retrieval misses={fn_retrieval.height:,}", "PASS"))
    return rows, metrics


# --------------------------------------------------------------------------- L5

def _read_id_lists(path: Path):
    """Yield (s1, [ids]) per data row, streamed: candidate_pairs.tsv is ~1 GB."""
    with path.open(encoding="utf-8") as fh:
        next(fh, None)
        for line in fh:
            s1, _, rest = line.rstrip("\n").partition("\t")
            yield s1, [x for x in rest.split(",") if x]


def layer_l5(cfg) -> tuple[list[dict], dict]:
    from src.stage2_search import country_is_done
    from src.stage2_vectorize import iter_countries
    out = Path(cfg.paths.output)
    sub, cand = out / "matching_results.tsv", out / "candidate_pairs.tsv"
    norm = _adir(cfg, "test") / "norm.parquet"
    if not (sub.exists() and cand.exists() and norm.exists()):
        return _skip("L5", "output TSVs or test norm.parquet missing: run the test pipeline")
    s1 = (pl.scan_parquet(norm).filter(pl.col("source") == 1)
          .select("entity_id", "country").collect())
    cmap = dict(zip(s1.get_column("entity_id").to_list(), s1.get_column("country").to_list()))
    required = len(cmap)

    seen: set[str] = set()
    dup_rows = bad_prefix = dup_in_list = not_subset = unknown_s1 = 0
    order_ok = True
    per: dict[str, list[int]] = {}   # country -> [s1, with candidates, with matches]
    for (a, ms), (b, cs) in zip(_read_id_lists(sub), _read_id_lists(cand)):
        if a != b:
            order_ok = False
        if a in seen:
            dup_rows += 1
        seen.add(a)
        if a not in cmap:
            unknown_s1 += 1
        for ids in (ms, cs):
            bad_prefix += sum(1 for x in ids if not (x.startswith("S2-") or x.startswith("S3-")))
            dup_in_list += len(ids) - len(set(ids))
        not_subset += len(set(ms) - set(cs))
        c = per.setdefault(cmap.get(a, "?"), [0, 0, 0])
        c[0] += 1
        c[1] += bool(cs)
        c[2] += bool(ms)
    missing = required - len(seen & cmap.keys())
    valid = (missing == 0 and dup_rows == 0 and bad_prefix == 0 and dup_in_list == 0
             and unknown_s1 == 0)
    rows = [_row("L5 submission format",
                 "every test S1 once, S2/S3 ids only, no duplicates",
                 f"missing={missing:,} duplicate_rows={dup_rows} unknown_s1={unknown_s1} "
                 f"bad_prefix={bad_prefix} dup_in_list={dup_in_list}",
                 "PASS" if valid else "FAIL"),
            _row("L5 matches are a subset of candidates", "0 ids outside candidates",
                 f"{not_subset:,}" + ("" if order_ok else " (row order differs between files)"),
                 "PASS" if not_subset == 0 else "WARN")]
    coverage = {}
    min_cov = float(cfg.evaluate.min_country_coverage)
    for country in iter_countries(cfg, "test"):
        n, with_c, with_m = per.get(country, [0, 0, 0])
        done = country_is_done(cfg, "test", country)
        cov = with_c / n if n else 0.0
        coverage[country] = {"s1": n, "with_candidates": with_c, "with_matches": with_m,
                             "search_complete": done, "candidate_coverage": round(cov, 4)}
        rows.append(_row(f"L5 test/{country or '(empty)'} searched",
                         f"search parts complete and >= {_pct(min_cov)} S1 with candidates",
                         f"complete={done} coverage={_pct(cov)} "
                         f"({with_c:,}/{n:,}; {with_m:,} with matches)",
                         "PASS" if done and cov >= min_cov else "WARN"))
    return rows, {"required_s1": required, "coverage": coverage, "valid_format": valid,
                  "matches_not_in_candidates": not_subset}


# --------------------------------------------------------------------------- driver

def evaluate(cfg, layers: list[str] | None = None) -> dict:
    """Run the chosen layers, write reports/layers/, return the metrics."""
    chosen = list(LAYERS) if not layers else layers
    unknown = sorted(set(chosen) - set(LAYERS))
    if unknown:
        raise ValueError(f"unknown layer(s) {unknown}; choose from {list(LAYERS)}")
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    metrics: dict = {"config_hash": cfg.hash, "layers": {}}

    needs_sv = {"L2", "L2m", "L4"} & set(chosen)
    sv = _searched_val(cfg) if needs_sv else None
    union = None
    for layer in LAYERS:
        if layer not in chosen:
            continue
        with step(f"evaluate {layer}"):
            if layer == "L0":
                rows, m = layer_l0(cfg)
            elif layer == "L1":
                rows, m = layer_l1(cfg)
            elif layer == "L2":
                rows, m = layer_l2(cfg, sv)
                union = m.pop("_union", None)
            elif layer == "L2m":
                rows, m = layer_l2m(cfg, sv, union)
            elif layer == "L3":
                rows, m = layer_l3(cfg)
            elif layer == "L4":
                rows, m = layer_l4(cfg, sv)
            else:
                rows, m = layer_l5(cfg)
        all_rows += rows
        metrics["layers"][layer] = m

    write_gates(all_rows, REPORT_DIR / "layer_gates.md")
    metrics["gates"] = all_rows
    metrics["n_fail"] = sum(r["status"] == "FAIL" for r in all_rows)
    metrics["n_warn"] = sum(r["status"] == "WARN" for r in all_rows)
    write_json(metrics, REPORT_DIR / "layer_metrics.json")
    print(f"\nlayer report: {REPORT_DIR / 'layer_gates.md'} "
          f"({metrics['n_fail']} FAIL, {metrics['n_warn']} WARN); "
          f"error samples: {DEBUG_DIR}/", flush=True)
    return metrics
