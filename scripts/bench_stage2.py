"""Time R1/R2/R4 on one country's real test pool and project the full Stage 2 hours.

Run on any machine to compare speed:  python scripts/bench_stage2.py india
Uses the same code path as the pipeline (`topk_t`, blocked pool), on a sample of
queries, so ms/query here is what the full search will see on this machine.
"""
from __future__ import annotations

import gc
import os
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import polars as pl  # noqa: E402

from src.config import load_config  # noqa: E402
from src.stage2_search import _matrix, country_frame, pool_matrix_t, topk_t  # noqa: E402
from src.stage2_vectorize import fit_country_vectorizers  # noqa: E402

N_QUERIES = 2000


def main(country: str) -> None:
    cfg = load_config("configs/default.yaml", [])
    t = time.time()
    frame = country_frame(cfg, "test", country)
    s1 = frame.filter(pl.col("source") == 1)
    pool = frame.filter(pl.col("source") != 1)
    vecs = fit_country_vectorizers(frame["name_core"].to_list(),
                                   frame["address_norm"].to_list(), cfg)
    out = {"machine": platform.processor() or platform.machine(), "cores": os.cpu_count(),
           "config_hash": cfg.hash, "country": country, "s1": s1.height,
           "pool": pool.height, "fit_s": round(time.time() - t)}
    del frame
    gc.collect()

    def cols(df: pl.DataFrame) -> tuple[list, list, list]:
        return (df["name_core"].to_list(), df["address_norm"].to_list(),
                df["addr_tier"].to_list())

    q = s1.sample(min(N_QUERIES, s1.height), seed=0)
    for rid, field in (("R1", "name"), ("R2", "addr")):
        pm = pool_matrix_t(_matrix(vecs, field, *cols(pool)))
        qm = _matrix(vecs, field, *cols(q))
        t = time.time()
        topk_t(qm, pm, int(cfg.stage2.k_name), int(cfg.stage2.threads))
        out[f"{rid}_ms_q"] = round(1000 * (time.time() - t) / q.height, 3)
        del pm
        gc.collect()

    st = pool_matrix_t(_matrix(vecs, "comb", *cols(s1)))
    pq = pool.sample(min(5 * N_QUERIES, pool.height), seed=0)
    qm = _matrix(vecs, "comb", *cols(pq))
    t = time.time()
    topk_t(qm, st, int(cfg.stage2.k_reverse), int(cfg.stage2.threads_reverse))
    out["R4_ms_q"] = round(1000 * (time.time() - t) / pq.height, 3)
    hours = (s1.height * (out["R1_ms_q"] + out["R2_ms_q"])
             + pool.height * out["R4_ms_q"]) / 3.6e6
    out["projected_search_h"] = round(hours, 2)
    print(out, flush=True)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "india")
