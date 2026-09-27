"""Error anatomy of a hypothesis: which pairs are still wrong, and what they look like."""
from __future__ import annotations

import sys

import numpy as np
import polars as pl
from sklearn.ensemble import HistGradientBoostingClassifier

from experiments import hypotheses
from experiments.harness import cfg, load
from src.stage2b_baseline import apply_d3


def main(name: str) -> None:
    feats, ids, truth = load()
    feats, features, kw, _ = getattr(hypotheses, name)(feats)
    c = cfg().stage3.model
    a, b = feats.filter(pl.col("half") == 0), feats.filter(pl.col("half") == 1)
    m = HistGradientBoostingClassifier(learning_rate=c.learning_rate, max_iter=c.max_iter,
                                       max_leaf_nodes=c.max_leaf_nodes,
                                       min_samples_leaf=c.min_samples_leaf,
                                       l2_regularization=c.l2_regularization,
                                       early_stopping=True, n_iter_no_change=20,
                                       random_state=42, **kw)
    m.fit(a.select(features).to_numpy().astype(np.float32), a["y"].to_numpy())
    b = b.with_columns(pl.Series("score", m.predict_proba(
        b.select(features).to_numpy().astype(np.float32))[:, 1]))
    t1 = float(sys.argv[2]) if len(sys.argv) > 2 else 0.7
    pred = apply_d3(b.select("s1_id", "cand_id", "score"), t1, 0.1, 0.7)
    pdf = pl.DataFrame([(q, x) for q, cs in pred.items() for x in cs],
                       schema=["s1_id", "cand_id"], orient="row").with_columns(pl.lit(1).alias("p"))
    d = b.join(pdf, on=["s1_id", "cand_id"], how="left").with_columns(pl.col("p").fill_null(0))
    norm = pl.scan_parquet("artifacts/train/norm.parquet").select(
        "entity_id", "name_norm", "address_norm").collect()
    d = (d.join(norm.rename({"entity_id": "s1_id", "name_norm": "na", "address_norm": "aa"}), on="s1_id")
          .join(norm.rename({"entity_id": "cand_id", "name_norm": "nb", "address_norm": "ab"}), on="cand_id"))
    fp = d.filter((pl.col("y") == 1 - 1) & (pl.col("p") == 1))
    fn = d.filter((pl.col("y") == 1) & (pl.col("p") == 0))
    print(f"FP {fp.height}  FN {fn.height}  TP {d.filter((pl.col('y')==1)&(pl.col('p')==1)).height}")
    pl.Config.set_tbl_width_chars(250); pl.Config.set_fmt_str_lengths(60); pl.Config.set_tbl_rows(25)
    cols = ["score", "na", "nb", "aa", "ab"]
    print("--- top FP"); print(fp.sort("score", descending=True).select(cols).head(20))
    print("--- FN near threshold"); print(fn.sort("score", descending=True).select(cols).head(15))
    print("--- FN lowest"); print(fn.sort("score").select(cols).head(10))


if __name__ == "__main__":
    main(sys.argv[1])
