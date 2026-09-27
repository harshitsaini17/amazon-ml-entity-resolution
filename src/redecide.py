"""Re-apply the decision rule to saved test scores, without re-running Stage 3.

    python -m src.redecide                       # the tuned rule (reports/stage3_best.json)
    python -m src.redecide --t1 0.80 --t2 0.75   # a stricter rule, for a second upload
    python -m src.redecide --t1 0.80 --out output/matching_results_t080.tsv

Reads artifacts/test/stage3_test_scores.parquet, written by `--stage 3 --split test`.
Seconds instead of the ~15-40 min of feature building: only the decision changes, so
the candidates (and candidate_pairs.tsv) stay exactly as they are.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import polars as pl

from src.config import load_config
from src.stage2b_baseline import _all_s1, _apply_best, write_submission
from src.stage3_model import best_path, test_scores_path


def redecide(cfg, rule: dict, out: Path) -> dict:
    """Write a submission from saved scores under `rule`; return a small summary."""
    path = test_scores_path(cfg)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run --stage 3 --split test first")
    meta = pl.read_parquet_metadata(path)
    if meta.get("config_hash") != cfg.hash:
        raise ValueError(f"{path} was written under config {meta.get('config_hash')!r}, "
                         f"not {cfg.hash!r}; re-run --stage 3 --split test")
    scored = pl.read_parquet(path)
    pred = _apply_best(scored, rule)
    all_s1 = _all_s1(cfg, "test")
    out.parent.mkdir(parents=True, exist_ok=True)
    write_submission(pred, all_s1, str(out))
    n_links = sum(len(v) for v in pred.values())
    return {"rule": rule, "out": str(out), "rows": len(all_s1),
            "non_empty": sum(1 for s in all_s1 if pred.get(s)), "links": n_links}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", default="configs/default.yaml")
    p.add_argument("--t1", type=float, help="threshold for an S1's best candidate")
    p.add_argument("--t2", type=float, help="threshold for its other candidates")
    p.add_argument("--alpha", type=float, help="D2/D3 relative-to-best factor")
    p.add_argument("--rule", choices=("D1", "D2", "D3"))
    p.add_argument("--out", default=None, help="default output/matching_results.tsv")
    args = p.parse_args(argv)
    cfg = load_config(args.config, [])
    rule = json.loads(best_path(cfg).read_text())
    for key in ("t1", "t2", "alpha", "rule"):
        if getattr(args, key) is not None:
            rule[key] = getattr(args, key)
    out = Path(args.out) if args.out else Path(cfg.paths.output) / "matching_results.tsv"
    print(json.dumps(redecide(cfg, rule, out)), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
