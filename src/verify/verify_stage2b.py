"""Stage 2b gates: the submission is well formed, honest, and beats doing nothing."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import polars as pl

from src.io_utils import read_json, write_gates
from src.stage2_merge import candidates_dir


def check_subset(pred: dict[str, set[str]], cands: dict[str, set[str]]) -> int:
    """Predictions that name an id absent from that entity's candidate list (G2b.2).

    A non-zero count means Stage 2b invented a match Stage 2 never retrieved, so the
    recall gates describe a different candidate set than the one submitted.
    """
    return sum(len(ids - cands.get(s1, set())) for s1, ids in pred.items())


def _read_submission(path: Path) -> dict[str, set[str]]:
    df = pl.read_csv(path, separator="\t", quote_char=None,
                     schema_overrides={"matched_entity_ids": pl.String})
    out: dict[str, set[str]] = {}
    for s1, ids in zip(df.get_column("source1_entity_id").to_list(),
                       df.get_column("matched_entity_ids").to_list()):
        out[s1] = set(ids.split(",")) if ids else set()
    return out


def verify(cfg, mode: str) -> tuple[dict, bool]:
    rows: list[dict] = []
    metrics: dict = {"mode": mode, "config_hash": cfg.hash}
    sub = Path(cfg.paths.output) / "matching_results.tsv"
    cand_tsv = Path(cfg.paths.output) / "candidate_pairs.tsv"

    # --- G2b.1: the official validator, unmodified, as a subprocess
    cmd = [sys.executable, "utils/validate_submission.py", "-m", str(sub),
           "-c", str(cand_tsv), "-t", str(Path(cfg.paths.dataset) / "test")]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    tail = (proc.stdout or proc.stderr).strip().splitlines()
    metrics["validator_exit"] = proc.returncode
    metrics["validator_tail"] = tail[-6:]
    rows.append({"gate": "G2b.1 official validator",
                 "threshold": "exit 0 (PASS, safe to submit)",
                 "measured": f"exit={proc.returncode}: {tail[-1] if tail else '(no output)'}",
                 "status": "PASS" if proc.returncode == 0 else "FAIL"})

    # --- G2b.2: predictions are a subset of candidates
    pred = _read_submission(sub)
    cands: dict[str, set[str]] = {}
    for part in sorted(candidates_dir(cfg, "test").rglob("*.parquet")):
        df = pl.read_parquet(part, columns=["s1_id", "cand_id"])
        for s1, c in zip(df.get_column("s1_id").to_list(),
                         df.get_column("cand_id").to_list()):
            cands.setdefault(s1, set()).add(c)
    violations = check_subset(pred, cands)
    metrics["subset_violations"] = violations
    metrics["n_rows"] = len(pred)
    metrics["n_non_empty"] = sum(1 for v in pred.values() if v)
    rows.append({"gate": "G2b.2 matches subset of candidates",
                 "threshold": "0 violations",
                 "measured": f"{violations} of {sum(len(v) for v in pred.values()):,} "
                             f"predicted ids absent from candidates",
                 "status": "PASS" if violations == 0 else "FAIL"})

    # --- G2b.3: beat the all-empty baseline on val by a clear margin
    # The submission comes from Stage 3 when it has been trained, else from Stage 2b;
    # judge whichever produced it.
    s3 = Path(f"reports/stage3_run_train_{mode}.json")
    tr = read_json(s3 if s3.exists() else f"reports/stage2b_run_train_{mode}.json")
    metrics["val_source"] = "stage3" if s3.exists() else "stage2b"
    base, got = tr.get("all_empty_baseline", 0.0), tr.get("best", {}).get("macro_f05", 0.0)
    metrics["val_macro_f05"] = got
    metrics["all_empty_baseline"] = base
    rows.append({"gate": "G2b.3 beats predicting nothing",
                 "threshold": "val macro F0.5 clearly above the all-empty baseline",
                 "measured": f"best={got:.4f} vs all-empty={base:.4f} "
                             f"({got - base:+.4f})",
                 "status": "PASS" if got > base * 1.5 else "FAIL"})

    ok = write_gates(rows, f"reports/stage2b_gates_{mode}.md")
    metrics["gates"] = rows
    return metrics, ok
