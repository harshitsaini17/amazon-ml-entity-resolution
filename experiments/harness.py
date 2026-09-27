"""Fast experiment loop for Stage 3: cached features, fit on half A, score on half B.

    python -m experiments.harness build          # compute + cache features (once, ~1 min)
    python -m experiments.harness run NAME [--seed S]

An experiment is a function in experiments/hypotheses.py taking the cached frame and
returning (frame, feature_list, model_kwargs, decision_kwargs). The protocol is identical
to src.stage3_model._run_train, so a harness number and an L4 number mean the same thing.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from src.config import load_config
from src.stage2b_baseline import _part_files, tune
from src.stage3_model import (FEATURES, _half, _pair_entities, _text_index, _train_ids,
                              build_features, corpus_idf)

CACHE = Path("artifacts/train/exp_features.parquet")
RESULTS = Path("experiments/results.jsonl")
CFG_ARGS = ["stage2.query_cap_per_country=25000"]


def cfg():
    return load_config("configs/default.yaml", CFG_ARGS)


def build() -> None:
    c = cfg()
    ids, truth, _ = _train_ids(c, "full")
    id_set = pl.Series(ids).implode()
    idf = corpus_idf(c, "train")
    text = _text_index(c, "train", _pair_entities(c, "train", pl.Series(ids)))
    frames = []
    for part in _part_files(c, "train"):
        cands = pl.read_parquet(part).filter(pl.col("s1_id").is_in(id_set))
        if cands.height:
            # Keep the raw text beside the features, so hypotheses can derive new ones.
            f = build_features(cands, text, idf)
            frames.append(f.join(cands.select("s1_id", "cand_id", "country"),
                                 on=["s1_id", "cand_id"], how="left"))
    feats = pl.concat(frames)
    gt = pl.DataFrame([(a, b) for a, bs in truth.items() for b in bs],
                      schema=["s1_id", "cand_id"], orient="row")
    feats = (feats.join(gt.with_columns(pl.lit(1, pl.Int8).alias("y")),
                        on=["s1_id", "cand_id"], how="left")
             .with_columns(pl.col("y").fill_null(0),
                           pl.Series("half", _half(feats["s1_id"], int(c.seed))).cast(pl.Int8)))
    feats.write_parquet(CACHE)
    Path("artifacts/train/exp_meta.json").write_text(json.dumps(
        {"ids": ids, "truth": {k: sorted(v) for k, v in truth.items()}}))
    print(f"cached {feats.height:,} pairs, {len(ids):,} entities -> {CACHE}")


def load() -> tuple[pl.DataFrame, list[str], dict[str, set[str]]]:
    meta = json.loads(Path("artifacts/train/exp_meta.json").read_text())
    return (pl.read_parquet(CACHE), meta["ids"],
            {k: set(v) for k, v in meta["truth"].items()})


def evaluate(feats: pl.DataFrame, features: list[str], ids: list[str],
             truth: dict[str, set[str]], seed: int = 42, model_kw: dict | None = None,
             decide=None) -> dict:
    c = cfg()
    m = c.stage3.model
    kw = dict(learning_rate=float(m.learning_rate), max_iter=int(m.max_iter),
              max_leaf_nodes=int(m.max_leaf_nodes), min_samples_leaf=int(m.min_samples_leaf),
              l2_regularization=float(m.l2_regularization), early_stopping=True,
              validation_fraction=0.1, n_iter_no_change=20, random_state=seed)
    kw.update(model_kw or {})
    a, b = feats.filter(pl.col("half") == 0), feats.filter(pl.col("half") == 1)
    Xa = a.select(features).to_numpy().astype(np.float32)
    Xb = b.select(features).to_numpy().astype(np.float32)
    t0 = time.time()
    model = HistGradientBoostingClassifier(**kw).fit(Xa, a["y"].to_numpy())
    fit_s = time.time() - t0
    scored = b.select("s1_id", "cand_id").with_columns(
        pl.Series("score", model.predict_proba(Xb)[:, 1].astype(np.float64)))
    ids_s = pl.Series(ids)
    b_ids = ids_s.filter(pl.Series(_half(ids_s, int(c.seed)) == 1)).to_list()
    truth_b = {q: truth[q] for q in b_ids if q in truth}
    if decide is not None:
        f05, best = decide(scored, truth_b, b_ids, c)
    else:
        _table, best = tune({"GBM": scored}, truth_b, c, True, b_ids, section=c.stage3)
        f05 = float(best["macro_f05"])
    return {"macro_f05": f05, "auc": float(roc_auc_score(b["y"].to_numpy(), scored["score"])),
            "n_iter": int(model.n_iter_), "fit_s": round(fit_s, 1),
            "n_features": len(features),
            "best": {k: best.get(k) for k in ("rule", "t1", "t2", "alpha") if k in best}}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["build", "run"])
    p.add_argument("name", nargs="?")
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    if args.cmd == "build":
        build()
        return
    from experiments import hypotheses
    feats, ids, truth = load()
    fn = getattr(hypotheses, args.name)
    feats, features, model_kw, decide = fn(feats)
    r = evaluate(feats, features, ids, truth, args.seed, model_kw, decide)
    r.update({"name": args.name, "seed": args.seed})
    with RESULTS.open("a") as fh:
        fh.write(json.dumps(r) + "\n")
    print(json.dumps(r))


if __name__ == "__main__":
    main()
