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

import json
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
)


def model_path(cfg) -> Path:
    return Path(cfg.paths.artifacts) / "stage3_model.joblib"


def val_scores_path(cfg) -> Path:
    return Path(cfg.paths.artifacts) / "train" / "stage3_val_scores.parquet"


def best_path(cfg) -> Path:
    return Path(cfg.paths.reports) / "stage3_best.json"


def _text_index(cfg, split: str) -> pl.DataFrame:
    return (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")
            .select("entity_id", *TEXT_COLS).collect())


def _fuzz(left: pl.Series, right: pl.Series, scorer) -> np.ndarray:
    """Elementwise rapidfuzz score in C++ across every core, 0-1."""
    if left.len() == 0:
        return np.zeros(0, dtype=np.float32)
    out = process.cpdist(left.fill_null("").to_list(), right.fill_null("").to_list(),
                         scorer=scorer, workers=-1)
    return np.asarray(out, dtype=np.float32) / 100.0


def _jaccard(a: pl.Series, b: pl.Series) -> np.ndarray:
    """Set Jaccard of two list[str] columns; 0 when either side is empty."""
    out = np.zeros(a.len(), dtype=np.float32)
    for i, (x, y) in enumerate(zip(a.to_list(), b.to_list())):
        if x and y:
            sx, sy = set(x), set(y)
            out[i] = len(sx & sy) / len(sx | sy)
    return out


def build_features(cands: pl.DataFrame, text: pl.DataFrame) -> pl.DataFrame:
    """Pair features for one candidate block. Returns s1_id, cand_id and FEATURES.

    Every feature is computed from the pair and from the candidate lists already in
    the block, never from labels, so the same code serves train and test.
    """
    side = {"a": "s1_id", "b": "cand_id"}
    df = cands
    for suffix, key in side.items():
        df = df.join(text.rename({c: f"{c}_{suffix}" for c in TEXT_COLS}
                                 | {"entity_id": key}), on=key, how="left")
    df = df.with_columns(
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
    }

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
        *[pl.Series(k, v) for k, v in feats.items()],
    )
    return out.select("s1_id", "cand_id",
                      *[pl.col(f).cast(pl.Float32).fill_null(-1.0) for f in FEATURES])


def _matrix(frame: pl.DataFrame) -> np.ndarray:
    return frame.select(FEATURES).to_numpy().astype(np.float32, copy=False)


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
    text = _text_index(cfg, "train")
    frames = []
    with step("stage3 features split=train"):
        for part in _part_files(cfg, "train"):
            c = pl.read_parquet(part).filter(pl.col("s1_id").is_in(id_set))
            if c.height:
                frames.append(build_features(c, text))
    del text
    feats = pl.concat(frames)
    del frames
    gt = pl.DataFrame([(a, b) for a, bs in truth.items() for b in bs],
                      schema=["s1_id", "cand_id"], orient="row")
    feats = (feats.join(gt.with_columns(pl.lit(1, pl.Int8).alias("y")),
                        on=["s1_id", "cand_id"], how="left")
             .with_columns(pl.col("y").fill_null(0)))
    half = _half(feats["s1_id"], int(cfg.seed))
    X, y = _matrix(feats), feats["y"].to_numpy()
    metrics.update({"countries": countries, "n_entities": len(all_s1),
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
    imp = _importance(model, X[b_mask][:20000], y[b_mask][:20000], int(cfg.seed))
    metrics["feature_importance_top"] = imp[:12]

    with step("stage3 refit on all"):
        final = _new_model(cfg, max_iter=n_iter).fit(X, y)
    model_path(cfg).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "features": FEATURES, "config_hash": cfg.hash}, model_path(cfg))
    write_json(best, best_path(cfg))
    _write_report(cfg, metrics, table)
    return metrics


def _importance(model, X: np.ndarray, y: np.ndarray, seed: int) -> list[list]:
    """Permutation importance on a small held-out slice (AUC drop), for the report."""
    from sklearn.inspection import permutation_importance
    if len(np.unique(y)) < 2:
        return []
    r = permutation_importance(model, X, y, scoring="roc_auc", n_repeats=2,
                               random_state=seed, n_jobs=1)
    order = np.argsort(-r.importances_mean)
    return [[FEATURES[i], round(float(r.importances_mean[i]), 4)] for i in order]


def _write_report(cfg, metrics: dict, table: pl.DataFrame) -> None:
    b, bd = metrics["best"], metrics["breakdown"]
    lines = ["# Stage 3 pair classifier (train val, out-of-sample half)", "",
             f"Countries: {', '.join(metrics['countries'])}. "
             f"{metrics['n_entities']:,} entities, {metrics['n_pairs']:,} candidate pairs, "
             f"candidate recall {metrics['candidate_recall']:.4f}.",
             f"Model: HistGradientBoosting, {metrics['n_iter']} iterations, "
             f"{len(FEATURES)} features. Fit on half A, decision tuned and scored on half B.",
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
    if tuple(bundle["features"]) != FEATURES:
        raise ValueError("saved model was trained on a different feature list; retrain")
    model, best = bundle["model"], json.loads(best_path(cfg).read_text())
    metrics["best"] = best
    text = _text_index(cfg, "test")
    pred: dict[str, set[str]] = {}
    with step("stage3 score+decide split=test"):
        for part in _part_files(cfg, "test"):
            cands = pl.read_parquet(part)
            if cands.height == 0:
                # A country with no candidates (merge skipped it) predicts nothing;
                # its entities still get empty rows from write_submission.
                continue
            f = build_features(cands, text)
            scored = f.select("s1_id", "cand_id").with_columns(
                pl.Series("score", model.predict_proba(_matrix(f))[:, 1].astype(np.float64)))
            # Parts hold complete s1 blocks, so per-entity rules see every candidate.
            pred.update(_apply_best(scored, best))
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
