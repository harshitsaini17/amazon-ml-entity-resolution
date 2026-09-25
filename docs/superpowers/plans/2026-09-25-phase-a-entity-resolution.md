# Business Entity Resolution — Phase A Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build Phase A — ingest/profile, normalize, two-way candidate search, heuristic baseline — producing validated `matching_results.tsv` + `candidate_pairs.tsv` and the Phase A report, then stop.

**Architecture:** One CLI entry point (`python -m src.run`) dispatches idempotent stages; each stage reads the previous stage's Parquet and writes its own, plus a metrics JSON and a gates markdown file. Retrieval is per-country sparse char-3-gram TF-IDF top-k (three forward retrievers + one reverse), streamed to partitioned Parquet so nothing full-size is ever held in RAM. Every `verify` step runs DuckDB SQL over Parquet so aggregation spills to disk instead of OOMing.

**Tech Stack:** Python 3.11, Polars (lazy), Parquet+zstd, DuckDB, scikit-learn TF-IDF, sparse_dot_topn, rapidfuzz, psutil, pytest.

**Spec:** `docs/PHASE_A_SPEC.md` (read it in full before Task 1; this plan argues from it and does not restate every metric).

## Global Constraints

Copied verbatim from the spec; every task's requirements implicitly include this section.

- **No external data.** No network calls anywhere in `src/` at run time: no geocoding, no business registries, no APIs, no web lookups. Downloading pip packages at setup time is fine.
- **Country is an open set.** Never hard-code, filter or one-hot encode to {US, India}. Test contains France, which is absent from train. Every code path must work for any country string.
- **Never modify raw TSVs.** Read them once, cache to Parquet, and work from the cache.
- **Licenses.** Any model must be MIT or Apache 2.0 and at most 8B parameters. Phase A needs no neural model.
- **Determinism.** Fixed seeds (42), sorted outputs. Re-running a stage must produce identical outputs.
- **Report honestly.** Never round a failed gate into a pass. If a number looks too good (for example, recall of 1.000), check for leakage and say so.
- **Unsupervised use of test records is allowed** (IDF weights, token frequencies, learned suffixes computed from test). Test has no labels; never invent or infer any.
- **No magic numbers in code.** All parameters come from `configs/default.yaml`.
- **Gate discipline.** If a gate fails, do not continue to the next stage. Write what failed, what was tried and the numbers into `reports/BLOCKERS.md`, then stop and report.
- **Out of scope:** LightGBM, pair features, cross-encoders, embeddings, LLMs, per-entity expected-F0.5 decision, country-swap validation, near-duplicate clustering. These are Phase B.
- **Frozen contracts** (keep names and columns stable; document any unavoidable change in the report): `norm.parquet`, `split.parquet`, `gt_links.parquet`, `gt_entities.parquet`, `candidates.parquet`, `reverse_top.parquet`.

### Measured environment (differs from the spec's assumption — see Task 0)

The spec says "assume at least 32 GB RAM". The actual machine has **15.4 GB RAM (~4 GB free with a browser open), 4 GB swap already 85% used, 12 cores, and 11 GB free disk**. Task 0 measures and projects; every later task is written to be streaming and per-country because of this.

## Review Focus

Input classes the spec implies but no stage's own gate exercises. Each has a test pinned to the task that owns the code.

1. **A business literally named `NA`, `None`, `null`, `nan` or `-`.** Polars' TSV reader converts these to null by default. The name must survive ingest as a real string. → Task 3.
2. **An address containing a raw `"` or a stray `\r`.** With `quote_char=None` an unbalanced quote must not shift columns or swallow rows; a lone `\r` must not split a record. → Task 3.
3. **An empty or whitespace-only country (H9).** Country is an open set that includes `""`. Every per-country loop (suffix learning, vectorizing, search) must process the empty-country group rather than crash or silently drop those records. → Tasks 6, 9.
4. **A name that is entirely legal suffix (`Limited`, `SARL`).** Stripping would empty `name_core`; the fallback to `name_norm` must apply, and G1.2 counts how often. → Task 5.
5. **An S1 entity with an empty address.** R2 is skipped and its combined vector is half-length, yet G2.1 still requires a candidate row for every query S1, and Stage 2b must emit a row with an empty `matched_entity_ids` field rather than dropping the entity. → Tasks 10, 13.

---

## File Structure

| File | Responsibility |
| --- | --- |
| `configs/default.yaml` | Every path, k value, threshold, seed, word list, abbreviation map |
| `src/config.py` | Load YAML into a frozen dataclass; compute the config hash used by G2.4 |
| `src/io_utils.py` | Parquet read/write helpers, run-log appending, step timing + peak memory |
| `src/metrics.py` | `f05`, `macro_f05`, `f05_breakdown` — the only place the metric is defined |
| `src/stage0_ingest.py` | TSV → Parquet, ground-truth explode, validation split |
| `src/stage0_profile.py` | DuckDB profile queries → `stage0_metrics_*.json` + samples |
| `src/stage1_normalize.py` | Country/text/abbrev normalization, numbers, address tiers |
| `src/stage1_suffixes.py` | Learned droppable suffixes and prefixes per country |
| `src/stage1_address_quality.py` | Tier assignment + `name_freq` / `name_freq_s1` |
| `src/stage2_vectorize.py` | Per-country TF-IDF matrices (name, address, combined) |
| `src/stage2_search.py` | Retrievers R1–R4, chunked top-k, streamed parts |
| `src/stage2_merge.py` | Union, cap to `K_total`, recompute all three cosines, final ranks |
| `src/stage2b_baseline.py` | `S_A`/`S_B` scores, rules D1–D3, tuning, submission writing |
| `src/verify/verify_stage{0,1,2,2b}.py` | Gate evaluation + report metrics per stage |
| `src/run.py` | CLI: `--stage`, `--verify`, `--split`, `--mode`, `--report` |
| `src/report.py` | Assembles `reports/PHASE_A_REPORT.md` + merged `phase_a_metrics.json` |
| `src/tests/test_*.py` | Metric, normalization, ingest-robustness, output-format tests |

Commit at the end of every task and push to `origin main`, so the GitHub history tracks progress task by task.

---

### Task 0: Capacity budget and environment pin

Establishes that the run can physically complete, and records the projection G2.5 asks for **before** any full-mode run.

**Files:**
- Create: `requirements.txt`, `configs/default.yaml`, `src/config.py`, `src/io_utils.py`, `reports/capacity_budget.md`
- Test: `src/tests/test_config.py`

**Interfaces:**
- Produces: `load_config(path: str = "configs/default.yaml") -> Config` (frozen dataclass, attribute access, `Config.hash: str` = sha256 of the canonical YAML dump, 12 hex chars); `io_utils.step(name: str)` context manager logging wall time + peak RSS to `reports/run_log.md`; `io_utils.write_parquet(df, path, partition_by=None)` (zstd level 3, statistics on).

- [ ] **Step 1: Create the virtual environment and pin dependencies**

```bash
cd business_entity_resolution
uv venv --python 3.11
uv pip install polars duckdb scikit-learn sparse_dot_topn rapidfuzz pyarrow psutil pyyaml pytest
uv pip freeze | grep -iE '^(polars|duckdb|scikit-learn|scipy|numpy|sparse.dot.topn|rapidfuzz|pyarrow|psutil|PyYAML|pytest|joblib|threadpoolctl|iniconfig|pluggy|packaging)=' > requirements.txt
cat requirements.txt
```

Expected: 3.11.x venv, resolvable set (already probed: polars 1.44.2, duckdb 1.5.5).

- [ ] **Step 2: Write the failing config test**

```python
# src/tests/test_config.py
from src.config import load_config

def test_config_exposes_paths_and_stable_hash():
    cfg = load_config("configs/default.yaml")
    assert cfg.seed == 42
    assert cfg.stage2.k_total == 100
    assert len(cfg.hash) == 12
    assert load_config("configs/default.yaml").hash == cfg.hash

def test_config_has_no_hardcoded_country_list():
    text = open("configs/default.yaml").read().lower()
    # Country is an open set: no country may be enumerated as a filter.
    assert "countries:" not in text
```

- [ ] **Step 3: Run it and confirm it fails**

Run: `python -m pytest src/tests/test_config.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.config'`.

- [ ] **Step 4: Write `configs/default.yaml`**

```yaml
seed: 42
paths:
  dataset: dataset
  artifacts: artifacts
  reports: reports
  output: output
ingest:
  separator: "\t"
  encoding: utf8-lossy
  # A business may literally be called "NA" or "None": only a truly empty field is missing.
  null_values: []
  expected_rows:
    train: {source1: 2206822, source2: 5034617, source3: 5285604, ground_truth: 2206822}
    test: {source1: 1732545, source2: 4887274, source3: 5082317}
split:
  val_modulus: 100
  val_threshold: 10          # md5(entity_id) % 100 < 10  -> val
dev:
  n_queries: 50000
  pool_sample_frac: 0.25
stage1:
  name_abbrev: {corporation: corp, limited: ltd, private: pvt, company: co, incorporated: inc}
  addr_abbrev: {road: rd, street: st, avenue: ave, av: ave, boulevard: blvd, bd: blvd,
                lane: ln, building: bldg, near: near, nr: near, opposite: opp, opp: opp}
  landmark_words: [near, opp, behind, beside, next, adjacent, facing, front, pres, cote, face, derriere]
  suffix:
    min_count: 50
    min_share: 0.0005        # max(50, 0.05% of the country's names)
    max_tail_tokens: 3
    max_head_tokens: 2
    droppability_min: 0.3    # labeled countries
    unlabeled_max_chars_per_token: 5
    unlabeled_min_distinct_heads: 20
  tier:
    vague_max_content_tokens: 3
    clear_min_content_tokens: 3
    clear_min_content_tokens_no_postcode: 5
stage2:
  ngram_range: [3, 3]
  analyzer: char_wb
  min_df: 2
  k_name: 50
  k_addr: 50
  k_comb: 50
  k_reverse: 5
  k_total: 100
  hard_cap: 150
  keep_top_per_retriever: 10
  query_chunk_rows: 100000
  hashing_fallback_features: 4194304   # 2^22
  vocab_max_features: 2000000          # switch to HashingVectorizer above this
  threads: 12
stage2b:
  grid: {t_min: 0.30, t_max: 0.95, t_step: 0.025}
  alpha_values: [0.80, 0.90, 0.95]
gates:
  g1_2_max_empty_core_share: 0.005
  g1_3_auc_tolerance: 0.002
  g1_4_min_same_country_share: 0.999
  g2_2_recall_pass: 0.97
  g2_2_recall_warn: 0.95
```

- [ ] **Step 5: Write `src/config.py`**

```python
"""Config loading. Every tunable lives in YAML; code holds no magic numbers."""
from __future__ import annotations
import hashlib, types
from pathlib import Path
from typing import Any
import yaml

class Config(types.SimpleNamespace):
    """Attribute-access view over the YAML tree."""
    @staticmethod
    def _wrap(value: Any) -> Any:
        if isinstance(value, dict):
            return Config(**{k: Config._wrap(v) for k, v in value.items()})
        if isinstance(value, list):
            return [Config._wrap(v) for v in value]
        return value

def load_config(path: str | Path = "configs/default.yaml") -> Config:
    raw = Path(path).read_text()
    tree = yaml.safe_load(raw)
    cfg = Config._wrap(tree)
    # Hash the canonical dump, not the file text, so comments never change the hash (G2.4).
    canonical = yaml.safe_dump(tree, sort_keys=True, default_flow_style=False)
    cfg.hash = hashlib.sha256(canonical.encode()).hexdigest()[:12]
    cfg.raw = tree
    return cfg
```

- [ ] **Step 6: Write `src/io_utils.py`**

```python
"""Parquet IO, run logging, and per-step time/memory accounting."""
from __future__ import annotations
import json, os, platform, resource, subprocess, time
from contextlib import contextmanager
from pathlib import Path
import polars as pl

ZSTD_LEVEL = 3

def machine_spec() -> dict:
    import psutil
    return {"cores": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "os": platform.platform(), "python": platform.python_version()}

def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except Exception:
        return "unknown"

@contextmanager
def step(name: str, log_path: str | Path = "reports/run_log.md"):
    """Time a step and record its peak RSS. Appends one row to the run log."""
    t0 = time.perf_counter()
    yield
    elapsed = time.perf_counter() - t0
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a") as fh:
        fh.write(f"| {time.strftime('%Y-%m-%d %H:%M:%S')} | {git_commit()} | {name} "
                 f"| {elapsed:.1f}s | {peak_gb:.2f} GB |\n")

def write_parquet(df: pl.DataFrame | pl.LazyFrame, path: str | Path, partition_by=None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    frame = df.collect() if isinstance(df, pl.LazyFrame) else df
    if partition_by:
        frame.write_parquet(path, compression="zstd", compression_level=ZSTD_LEVEL,
                            partition_by=partition_by, statistics=True)
    else:
        frame.write_parquet(path, compression="zstd", compression_level=ZSTD_LEVEL, statistics=True)

def write_json(obj: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(obj, indent=2, sort_keys=True, default=str))

def write_gates(rows: list[dict], path: str | Path) -> bool:
    """rows: [{gate, threshold, measured, status}]. Returns True if no FAIL. Never soften a FAIL."""
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    lines = ["| Gate | Threshold | Measured | Status |", "| --- | --- | --- | --- |"]
    lines += [f"| {r['gate']} | {r['threshold']} | {r['measured']} | {r['status']} |" for r in rows]
    Path(path).write_text("\n".join(lines) + "\n")
    return not any(r["status"] == "FAIL" for r in rows)
```

- [ ] **Step 7: Run the config tests and confirm they pass**

Run: `python -m pytest src/tests/test_config.py -v`
Expected: 2 passed.

- [ ] **Step 8: Measure the capacity budget and write `reports/capacity_budget.md`**

Ingest 200,000 rows of `train_source2.tsv` to Parquet, measure bytes/row, and project. Record in the file: free disk, total/available RAM, cores; measured bytes/row for `raw_*.parquet` and `norm.parquet`; projected full sizes for all seven raw files, both `norm.parquet`, `candidates.parquet` at `K_total=100` for train (2.2M x 100 = 220M rows) and test (1.73M x 100 = 173M rows), `reverse_top.parquet`, and `candidate_pairs.tsv`; the sum against free disk.

```bash
python - <<'PY'
import polars as pl, os
from src.io_utils import write_parquet
lf = pl.read_csv("dataset/train/train_source2.tsv", separator="\t", quote_char=None,
                 infer_schema=False, encoding="utf8-lossy", n_rows=200_000)
write_parquet(lf, "/tmp/probe.parquet")
b = os.path.getsize("/tmp/probe.parquet")
print(f"raw parquet bytes/row: {b/200_000:.1f}")
print(f"projected 7 raw files (26.4M rows): {b/200_000*26_436_000/2**30:.2f} GB")
PY
```

- [ ] **Step 9: Decide the disk strategy from the measurement and record it**

If the projected total exceeds free disk, apply these in order and write which were used into `reports/capacity_budget.md` and the report's "Surprises" section:
  1. Partition `candidates.parquet` by country and write parts streaming (already the design).
  2. Drop `--split train` candidates for the `fit` half to a separate partition so `val` evaluation can run without the full train file present.
  3. Switch `s1_id`/`cand_id` in `candidates.parquet` to int32 surrogates, shipping `artifacts/{split}/id_map.parquet` (`entity_id`, `uid`, `source`) so Phase B can rejoin. This changes a frozen contract, so it MUST be documented in the report.
If it still does not fit, this is a G2.5 blocker: write `reports/BLOCKERS.md` with the numbers and stop.

- [ ] **Step 10: Commit and push**

```bash
git add requirements.txt configs src/config.py src/io_utils.py src/tests/test_config.py reports/capacity_budget.md
git commit -m "feat: config loader, IO helpers and measured capacity budget"
git push
```

---

### Task 1: The metric (gate G6.1)

The scorer comes first: **no stage may report an F0.5 number until these tests pass.** A wrong metric invalidates every tuning decision in Stage 2b.

**Files:**
- Create: `src/metrics.py`
- Test: `src/tests/test_metrics.py`

**Interfaces:**
- Produces: `f05(pred: set[str], truth: set[str]) -> float`; `macro_f05(pred: dict[str, set[str]], truth: dict[str, set[str]]) -> float` (averaged over every S1 in `truth`; an S1 missing from `pred` counts as an empty prediction); `f05_breakdown(pred, truth, singletons: set[str]) -> dict` with keys `macro_f05`, `macro_f05_singletons`, `macro_f05_non_singletons`, `pair_precision`, `pair_recall`, `non_singleton_empty_pred_share`, `singleton_non_empty_pred_share`.

- [ ] **Step 1: Write the failing tests**

```python
# src/tests/test_metrics.py
import pytest
from src.metrics import f05, macro_f05, f05_breakdown

def test_spec_example_scores_0_714():
    pred = {"S2-00047", "S2-00193", "S3-00812"}
    truth = {"S2-00047", "S3-00812"}
    assert round(f05(pred, truth), 3) == 0.714

def test_empty_truth_and_empty_pred_is_one():
    assert f05(set(), set()) == 1.0

def test_empty_truth_with_prediction_is_zero():
    assert f05({"S2-1"}, set()) == 0.0

def test_non_empty_truth_with_empty_pred_is_zero():
    assert f05(set(), {"S2-1"}) == 0.0

def test_perfect_prediction_is_one():
    assert f05({"S2-1", "S3-2"}, {"S2-1", "S3-2"}) == 1.0

def test_precision_weighs_double():
    # One extra false positive must cost more than one miss.
    extra_fp = f05({"S2-1", "S2-2", "S2-3"}, {"S2-1", "S2-2"})
    one_miss = f05({"S2-1"}, {"S2-1", "S2-2"})
    # The false positive must score LOWER: extra_fp=0.714 (P=2/3, R=1) vs
    # one_miss=0.833 (P=1, R=1/2), so the FP costs 0.286 and the miss 0.167.
    assert extra_fp < one_miss

def test_macro_counts_missing_pred_entity_as_empty():
    truth = {"S1-a": {"S2-1"}, "S1-b": set()}
    # S1-a absent from pred -> 0.0 ; S1-b empty truth, empty pred -> 1.0
    assert macro_f05({}, truth) == 0.5

def test_breakdown_reports_all_required_keys():
    truth = {"S1-a": {"S2-1", "S3-2"}, "S1-b": set(), "S1-c": {"S2-9"}}
    pred = {"S1-a": {"S2-1"}, "S1-b": {"S2-5"}, "S1-c": set()}
    out = f05_breakdown(pred, truth, singletons={"S1-b"})
    for key in ("macro_f05", "macro_f05_singletons", "macro_f05_non_singletons",
                "pair_precision", "pair_recall", "non_singleton_empty_pred_share",
                "singleton_non_empty_pred_share"):
        assert key in out
    assert out["pair_precision"] == pytest.approx(1 / 2)   # 1 TP of 2 predicted
    assert out["pair_recall"] == pytest.approx(1 / 3)      # 1 TP of 3 true
    assert out["singleton_non_empty_pred_share"] == 1.0
    assert out["non_singleton_empty_pred_share"] == pytest.approx(0.5)
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `python -m pytest src/tests/test_metrics.py -v`
Expected: FAIL, `ModuleNotFoundError: No module named 'src.metrics'`.

- [ ] **Step 3: Implement `src/metrics.py`**

```python
"""F0.5 per S1 entity, macro-averaged. Precision counts twice as much as recall."""
from __future__ import annotations

BETA_SQ = 0.25  # beta = 0.5

def f05(pred: set[str], truth: set[str]) -> float:
    """Edge cases per spec: empty/empty = 1.0; empty truth + any prediction = 0.0;
    non-empty truth + empty prediction = 0.0."""
    if not truth:
        return 1.0 if not pred else 0.0
    if not pred:
        return 0.0
    tp = len(pred & truth)
    if tp == 0:
        return 0.0
    precision = tp / len(pred)
    recall = tp / len(truth)
    return (1 + BETA_SQ) * precision * recall / (BETA_SQ * precision + recall)

def macro_f05(pred: dict[str, set[str]], truth: dict[str, set[str]]) -> float:
    if not truth:
        return 0.0
    return sum(f05(pred.get(s1, set()), t) for s1, t in truth.items()) / len(truth)

def f05_breakdown(pred: dict[str, set[str]], truth: dict[str, set[str]],
                  singletons: set[str]) -> dict:
    sing = {s: t for s, t in truth.items() if s in singletons}
    non_sing = {s: t for s, t in truth.items() if s not in singletons}
    tp = sum(len(pred.get(s, set()) & t) for s, t in truth.items())
    n_pred = sum(len(pred.get(s, set())) for s in truth)
    n_true = sum(len(t) for t in truth.values())
    return {
        "macro_f05": macro_f05(pred, truth),
        "macro_f05_singletons": macro_f05(pred, sing) if sing else None,
        "macro_f05_non_singletons": macro_f05(pred, non_sing) if non_sing else None,
        "pair_precision": tp / n_pred if n_pred else 0.0,
        "pair_recall": tp / n_true if n_true else 0.0,
        "non_singleton_empty_pred_share":
            sum(1 for s in non_sing if not pred.get(s)) / len(non_sing) if non_sing else 0.0,
        "singleton_non_empty_pred_share":
            sum(1 for s in sing if pred.get(s)) / len(sing) if sing else 0.0,
    }
```

- [ ] **Step 4: Run the tests and confirm they pass — this is gate G6.1**

Run: `python -m pytest src/tests/test_metrics.py -v`
Expected: 8 passed. Record G6.1 PASS in `reports/stage6_gates.md`.

- [ ] **Step 5: Commit and push**

```bash
git add src/metrics.py src/tests/test_metrics.py reports/stage6_gates.md
git commit -m "feat: macro F0.5 scorer with spec edge cases (gate G6.1)"
git push
```

---

### Task 2: CLI entry point

**Files:**
- Create: `src/run.py`, `src/__init__.py`, `src/verify/__init__.py`, `src/tests/__init__.py`
- Test: `src/tests/test_cli.py`

**Interfaces:**
- Produces: `python -m src.run --stage 0|1|2|2b --split train|test --mode dev|full`, `--verify 0|1|2|2b --mode dev|full`, `--report`. Each stage module exposes `run(cfg, split: str, mode: str) -> dict`; each verify module exposes `verify(cfg, mode: str) -> tuple[dict, bool]` returning (metrics, all_gates_ok).

- [ ] **Step 1: Write the failing test**

```python
# src/tests/test_cli.py
import subprocess, sys

def test_cli_rejects_unknown_stage():
    r = subprocess.run([sys.executable, "-m", "src.run", "--stage", "7", "--split", "train"],
                       capture_output=True, text=True)
    assert r.returncode != 0

def test_cli_help_lists_all_stages():
    r = subprocess.run([sys.executable, "-m", "src.run", "--help"], capture_output=True, text=True)
    assert r.returncode == 0
    for token in ("--stage", "--verify", "--split", "--mode", "--report"):
        assert token in r.stdout
```

- [ ] **Step 2: Run it and confirm it fails**

Run: `python -m pytest src/tests/test_cli.py -v`
Expected: FAIL (no module `src.run`).

- [ ] **Step 3: Implement `src/run.py`**

```python
"""Single CLI entry point. Stages are idempotent and read the previous stage's Parquet."""
from __future__ import annotations
import argparse, sys
from src.config import load_config
from src.io_utils import machine_spec, step, write_json

STAGES = {"0": "stage0", "1": "stage1", "2": "stage2", "2b": "stage2b"}

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="src.run", description="Business Entity Resolution Phase A")
    p.add_argument("--stage", choices=list(STAGES))
    p.add_argument("--verify", choices=list(STAGES))
    p.add_argument("--split", choices=["train", "test"], default="train")
    p.add_argument("--mode", choices=["dev", "full"], default="dev")
    p.add_argument("--report", action="store_true")
    p.add_argument("--config", default="configs/default.yaml")
    args = p.parse_args(argv)
    if not (args.stage or args.verify or args.report):
        p.error("one of --stage, --verify or --report is required")

    cfg = load_config(args.config)
    print(f"machine: {machine_spec()} | config hash: {cfg.hash}", file=sys.stderr)

    if args.report:
        from src import report
        report.assemble(cfg)
        return 0

    if args.stage:
        name = STAGES[args.stage]
        mod = __import__(f"src.{name}_ingest" if args.stage == "0" else
                         f"src.{name}_normalize" if args.stage == "1" else
                         f"src.{name}_search" if args.stage == "2" else
                         f"src.{name}_baseline", fromlist=["run"])
        with step(f"stage{args.stage} run {args.split} {args.mode}"):
            metrics = mod.run(cfg, args.split, args.mode)
        write_json(metrics, f"reports/stage{args.stage}_run_{args.split}_{args.mode}.json")
        return 0

    mod = __import__(f"src.verify.verify_stage{args.verify}", fromlist=["verify"])
    with step(f"verify{args.verify} {args.mode}"):
        metrics, ok = mod.verify(cfg, args.mode)
    write_json(metrics, f"reports/stage{args.verify}_metrics_{args.mode}.json")
    if not ok:
        print(f"GATE FAILURE in stage {args.verify}. See reports/BLOCKERS.md", file=sys.stderr)
        return 1          # a failed gate must stop the pipeline
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_cli.py -v`
Expected: 2 passed.

- [ ] **Step 5: Commit and push**

```bash
git add src/__init__.py src/run.py src/verify/__init__.py src/tests/
git commit -m "feat: CLI entry point dispatching stages and verifies"
git push
```

---

### Task 3: Stage 0 ingest — TSV to Parquet, ground truth, split

The single most bug-prone step. Reads each TSV exactly once.

**Files:**
- Create: `src/stage0_ingest.py`
- Test: `src/tests/test_ingest.py`

**Interfaces:**
- Consumes: `load_config`, `io_utils.write_parquet`.
- Produces: `read_source_tsv(path: str, source: int) -> pl.DataFrame` with columns `entity_id`, `source` (Int8), `name_raw`, `address_raw`, `country_raw`; `scan_file_integrity(path: str, n_expected_fields: int) -> dict` returning `{"rows", "malformed_rows", "replaced_chars"}`; `run(cfg, split, mode) -> dict`. Writes `artifacts/{split}/raw_s{1,2,3}.parquet`, `artifacts/train/gt_links.parquet` (`s1_id`, `match_id`, `match_source`), `artifacts/train/gt_entities.parquet` (`s1_id`, `n_matches`, `n_s2`, `n_s3`, `is_singleton`), `artifacts/train/split.parquet` (`entity_id`, `split`).

- [ ] **Step 1: Write the failing robustness tests (Review Focus 1 and 2)**

```python
# src/tests/test_ingest.py
import polars as pl
from src.stage0_ingest import read_source_tsv, scan_file_integrity, explode_ground_truth, assign_split

def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text, encoding="utf-8")
    return str(p)

def test_literal_na_and_none_names_survive_as_strings(tmp_path):
    path = _write(tmp_path, "s1.tsv",
        "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
        "S1-1\tNA\t1 Main St\tUS\n"
        "S1-2\tNone\t2 Main St\tUS\n"
        "S1-3\tnull\t3 Main St\tUS\n"
        "S1-4\tnan\t4 Main St\tUS\n")
    df = read_source_tsv(path, 1)
    assert df["name_raw"].to_list() == ["NA", "None", "null", "nan"]
    assert df["name_raw"].null_count() == 0

def test_embedded_quote_does_not_shift_columns(tmp_path):
    path = _write(tmp_path, "s2.tsv",
        "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
        'S2-1\tJoe"s Diner\t5 "A" Block, Sector 2\tIndia\n'
        "S2-2\tPlain\t6 Main St\tUS\n")
    df = read_source_tsv(path, 2)
    assert df.height == 2
    assert df["name_raw"][0] == 'Joe"s Diner'
    assert df["address_raw"][0] == '5 "A" Block, Sector 2'
    assert df["country_raw"].to_list() == ["India", "US"]

def test_empty_field_is_missing_but_whitespace_is_kept(tmp_path):
    path = _write(tmp_path, "s3.tsv",
        "entity_id\tbusiness_name\tbusiness_address\tcountry\n"
        "S3-1\tShop\t\tUS\n")
    df = read_source_tsv(path, 3)
    assert df["address_raw"][0] in (None, "")

def test_source_column_comes_from_prefix(tmp_path):
    path = _write(tmp_path, "s2.tsv",
        "entity_id\tbusiness_name\tbusiness_address\tcountry\nS2-9\tX\t1 St\tUS\n")
    assert read_source_tsv(path, 2)["source"].to_list() == [2]

def test_integrity_scan_counts_malformed_rows_and_replacements(tmp_path):
    good = "entity_id\tbusiness_name\tbusiness_address\tcountry\nS1-1\tA\tB\tUS\n"
    assert scan_file_integrity(_write(tmp_path, "g.tsv", good), 4)["malformed_rows"] == 0
    bad = good + "S1-2\tA\tB\n"          # three fields, not four
    assert scan_file_integrity(_write(tmp_path, "b.tsv", bad), 4)["malformed_rows"] == 1

def test_ground_truth_explodes_and_marks_singletons(tmp_path):
    path = _write(tmp_path, "gt.tsv",
        "source1_entity_id\tmatched_entity_ids\n"
        "S1-1\tS2-10,S3-20,S3-21\n"
        "S1-2\t\n")
    links, ents = explode_ground_truth(path)
    assert links.height == 3
    assert sorted(links.filter(pl.col("s1_id") == "S1-1")["match_source"].to_list()) == [2, 3, 3]
    row = ents.filter(pl.col("s1_id") == "S1-2").row(0, named=True)
    assert row["is_singleton"] is True and row["n_matches"] == 0
    row1 = ents.filter(pl.col("s1_id") == "S1-1").row(0, named=True)
    assert (row1["n_s2"], row1["n_s3"], row1["n_matches"]) == (1, 2, 3)

def test_split_is_deterministic_md5_bucket():
    ids = pl.DataFrame({"entity_id": [f"S1-{i}" for i in range(2000)]})
    a = assign_split(ids, modulus=100, threshold=10)
    b = assign_split(ids, modulus=100, threshold=10)
    assert a.equals(b)
    share = (a["split"] == "val").mean()
    assert 0.07 < share < 0.13          # ~10%
```

- [ ] **Step 2: Run them and confirm they fail**

Run: `python -m pytest src/tests/test_ingest.py -v`
Expected: FAIL (no module `src.stage0_ingest`).

- [ ] **Step 3: Implement `src/stage0_ingest.py`**

```python
"""Stage 0: read every TSV exactly once into Parquet, explode labels, build the split.

Raw TSVs are never modified. Reader settings matter: quote_char=None because
addresses contain bare quote characters, infer_schema=False so every column is a
string, and no null_values list because a business may literally be called "NA".
"""
from __future__ import annotations
import hashlib
from pathlib import Path
import polars as pl
from src.io_utils import write_parquet

SCHEMA_IN = ["entity_id", "business_name", "business_address", "country"]
REPLACEMENT_CHAR = "�"

def read_source_tsv(path: str | Path, source: int) -> pl.DataFrame:
    df = pl.read_csv(
        path, separator="\t", quote_char=None, has_header=True,
        infer_schema=False, encoding="utf8-lossy",
        missing_utf8_is_empty_string=False,   # only a truly empty field is missing
        truncate_ragged_lines=False,
    )
    assert df.columns == SCHEMA_IN, f"unexpected header in {path}: {df.columns}"
    return df.select(
        pl.col("entity_id"),
        pl.lit(source, dtype=pl.Int8).alias("source"),
        pl.col("business_name").alias("name_raw"),
        pl.col("business_address").alias("address_raw"),
        pl.col("country").alias("country_raw"),
    )

def scan_file_integrity(path: str | Path, n_expected_fields: int) -> dict:
    """Streaming byte scan for G0.2: ragged rows and lossy-decode replacements."""
    rows = malformed = replaced = 0
    with open(path, "rb") as fh:
        next(fh, None)                                    # skip header
        for line in fh:
            rows += 1
            text = line.rstrip(b"\r\n").decode("utf-8", errors="replace")
            if text.count("\t") + 1 != n_expected_fields:
                malformed += 1
            replaced += text.count(REPLACEMENT_CHAR)
    return {"rows": rows, "malformed_rows": malformed, "replaced_chars": replaced}

def explode_ground_truth(path: str | Path) -> tuple[pl.DataFrame, pl.DataFrame]:
    gt = pl.read_csv(path, separator="\t", quote_char=None, has_header=True,
                     infer_schema=False, encoding="utf8-lossy",
                     missing_utf8_is_empty_string=True)
    assert gt.columns == ["source1_entity_id", "matched_entity_ids"], gt.columns
    gt = gt.rename({"source1_entity_id": "s1_id"})
    links = (gt.with_columns(pl.col("matched_entity_ids").str.split(","))
               .explode("matched_entity_ids")
               .rename({"matched_entity_ids": "match_id"})
               .with_columns(pl.col("match_id").str.strip_chars())
               .filter(pl.col("match_id").is_not_null() & (pl.col("match_id") != ""))
               .with_columns(pl.col("match_id").str.slice(1, 1).cast(pl.Int8).alias("match_source"))
               .select("s1_id", "match_id", "match_source")
               .sort("s1_id", "match_id"))
    counts = links.group_by("s1_id").agg(
        pl.len().alias("n_matches"),
        (pl.col("match_source") == 2).sum().alias("n_s2"),
        (pl.col("match_source") == 3).sum().alias("n_s3"))
    ents = (gt.select("s1_id").join(counts, on="s1_id", how="left")
              .with_columns(pl.col("n_matches").fill_null(0), pl.col("n_s2").fill_null(0),
                            pl.col("n_s3").fill_null(0))
              .with_columns((pl.col("n_matches") == 0).alias("is_singleton"))
              .sort("s1_id"))
    return links, ents

def assign_split(ids: pl.DataFrame, modulus: int, threshold: int) -> pl.DataFrame:
    """val = md5(entity_id) % modulus < threshold. By S1 entity, never by pair."""
    bucket = [int(hashlib.md5(e.encode()).hexdigest(), 16) % modulus
              for e in ids["entity_id"].to_list()]
    return ids.with_columns(
        pl.Series("split", ["val" if b < threshold else "fit" for b in bucket])).sort("entity_id")

def run(cfg, split: str, mode: str) -> dict:
    ddir = Path(cfg.paths.dataset) / split
    adir = Path(cfg.paths.artifacts) / split
    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash, "files": {}}
    for source in (1, 2, 3):
        tsv = ddir / f"{split}_source{source}.tsv"
        integrity = scan_file_integrity(tsv, len(SCHEMA_IN))
        df = read_source_tsv(tsv, source)
        assert df.height == integrity["rows"], (
            f"{tsv}: polars read {df.height} rows, byte scan saw {integrity['rows']}")
        write_parquet(df.sort("entity_id"), adir / f"raw_s{source}.parquet")
        metrics["files"][f"source{source}"] = {**integrity, "rows_parquet": df.height}
        del df
    if split == "train":
        links, ents = explode_ground_truth(ddir / "train_ground_truth.tsv")
        write_parquet(links, adir / "gt_links.parquet")
        write_parquet(ents, adir / "gt_entities.parquet")
        metrics["files"]["ground_truth"] = {"rows": ents.height, "links": links.height}
        s1_ids = pl.read_parquet(adir / "raw_s1.parquet", columns=["entity_id"])
        write_parquet(assign_split(s1_ids, cfg.split.val_modulus, cfg.split.val_threshold),
                      adir / "split.parquet")
    return metrics
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_ingest.py -v`
Expected: 7 passed.

- [ ] **Step 5: Run Stage 0 on both splits**

```bash
python -m src.run --stage 0 --split train --mode full
python -m src.run --stage 0 --split test  --mode full
ls -la artifacts/train artifacts/test
```

Expected: 3 raw Parquet files per split plus the three train label/split files. Note wall time and peak RSS from `reports/run_log.md`.

- [ ] **Step 6: Commit and push**

```bash
git add src/stage0_ingest.py src/tests/test_ingest.py reports/run_log.md
git commit -m "feat: stage 0 ingest with quote-safe, NA-preserving TSV reader"
git push
```

---

### Task 4: Stage 0 profile and verify (gates G0.1–G0.5)

**Files:**
- Create: `src/stage0_profile.py`, `src/verify/verify_stage0.py`
- Modify: `src/run.py` (route `--stage 0` to also call the profile after ingest)

**Interfaces:**
- Consumes: the Parquet files from Task 3.
- Produces: `verify(cfg, mode) -> tuple[dict, bool]` writing `reports/stage0_metrics_full.json`, `reports/stage0_gates_full.md`, and samples under `reports/stage0_samples/`.

- [ ] **Step 1: Write the failing gate test**

```python
# src/tests/test_verify_stage0.py
import polars as pl
from src.verify.verify_stage0 import check_id_integrity, check_gt_coverage

def test_detects_duplicate_and_wrong_prefix_ids():
    s1 = pl.DataFrame({"entity_id": ["S1-1", "S1-1", "S2-3"]})
    out = check_id_integrity({1: s1})
    assert out["duplicate_ids"] == 1 and out["wrong_prefix"] == 1

def test_detects_id_present_in_two_files():
    frames = {2: pl.DataFrame({"entity_id": ["S2-1"]}), 3: pl.DataFrame({"entity_id": ["S2-1"]})}
    assert check_id_integrity(frames)["cross_file_ids"] == 1

def test_gt_coverage_flags_missing_and_duplicated_s1():
    s1 = pl.DataFrame({"entity_id": ["S1-1", "S1-2"]})
    ents = pl.DataFrame({"s1_id": ["S1-1", "S1-1"]})
    out = check_gt_coverage(s1, ents)
    assert out["missing_from_gt"] == 1 and out["duplicated_in_gt"] == 1
```

- [ ] **Step 2: Run and confirm it fails**

Run: `python -m pytest src/tests/test_verify_stage0.py -v`
Expected: FAIL (module missing).

- [ ] **Step 3: Implement the integrity checks in `src/verify/verify_stage0.py`**

```python
"""Stage 0 gates G0.1-G0.5 plus the profile metrics. DuckDB does the heavy aggregation."""
from __future__ import annotations
import json
from pathlib import Path
import duckdb, polars as pl
from src.io_utils import write_gates, write_json

def check_id_integrity(frames: dict[int, pl.DataFrame]) -> dict:
    dup = wrong = 0
    seen: dict[str, int] = {}
    cross = 0
    for source, df in frames.items():
        ids = df["entity_id"].to_list()
        dup += len(ids) - len(set(ids))
        wrong += sum(1 for i in ids if not i.startswith(f"S{source}-"))
        for i in set(ids):
            if i in seen and seen[i] != source:
                cross += 1
            seen[i] = source
    return {"duplicate_ids": dup, "wrong_prefix": wrong, "cross_file_ids": cross}

def check_gt_coverage(s1: pl.DataFrame, gt_entities: pl.DataFrame) -> dict:
    s1_ids = set(s1["entity_id"].to_list())
    gt_ids = gt_entities["s1_id"].to_list()
    return {"missing_from_gt": len(s1_ids - set(gt_ids)),
            "duplicated_in_gt": len(gt_ids) - len(set(gt_ids)),
            "extra_in_gt": len(set(gt_ids) - s1_ids)}
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_verify_stage0.py -v`
Expected: 3 passed.

- [ ] **Step 5: Add the profile queries and the gate table**

Extend `verify_stage0.py` with a `verify(cfg, mode)` that opens DuckDB over the Parquet files and produces every metric in spec section 7 under the spec's exact JSON keys: `gt.links`, `gt.singletons`, `gt.match_hist` (buckets 0,1,2,3,4,5-9,10-19,20+ and max, also per country and for S2-only/S3-only), `gt.source_mix`, `gt.multi_owner_ids`, `pool.unowned_share`, `pool.ratio`, `pool.test_unowned_est`, `country.values` and `country.cross_pair_share` (H9), `fields.*`, `dups.*`, `pairs.raw_sim`. Gate rows:

| Gate | Threshold | Source of measured value |
| --- | --- | --- |
| G0.1 | within 1 of `cfg.ingest.expected_rows` | `files.*.rows` |
| G0.2 | 0 malformed rows; replacements reported | `files.*.malformed_rows` |
| G0.3 | 0 violations | `check_id_integrity` |
| G0.4 | 0 missing, 0 duplicated | `check_gt_coverage` |
| G0.5 | 0 violations | anti-join of `gt_links.match_id` against S2/S3 IDs; no `S1-` in matches; no duplicate ID within a list |

`gt.multi_owner_ids` uses `SELECT count(*) FROM (SELECT match_id FROM gt_links GROUP BY 1 HAVING count(DISTINCT s1_id) > 1)` and writes 20 examples to `reports/stage0_samples/multi_owner.tsv`. If it is above 0, set `metrics["flags"]["one_owner_unsafe"] = True` — Stage 2b must then skip rule D3.

`pairs.raw_sim` samples at most 200,000 true pairs (seed 42) rather than all 7.6M, and the JSON records `pairs.raw_sim.sample_size` so the report states it.

Write the samples spec section 7 lists: 100 random true pairs per country side by side, 30 true pairs per match-count bucket, 100 random test records per test-only country, 50 empty-address records per source.

- [ ] **Step 6: Run the verify and check every gate**

```bash
python -m src.run --verify 0 --mode full
cat reports/stage0_gates_full.md
```

Expected: G0.1–G0.5 all PASS. Row counts must match the measured truth: source1 2,206,822 / source2 5,034,617 / source3 5,285,604 / gt 2,206,822 for train and 1,732,545 / 4,887,274 / 5,082,317 for test (already confirmed by `wc -l` minus header). If any gate FAILs, write `reports/BLOCKERS.md` and stop.

- [ ] **Step 7: Commit and push**

```bash
git add src/stage0_profile.py src/verify/verify_stage0.py src/tests/test_verify_stage0.py reports/
git commit -m "feat: stage 0 profile and integrity gates G0.1-G0.5"
git push
```

---

### Task 5: Stage 1 normalization primitives

Language-independent text cleaning. Uses `\p{L}\p{N}` classes, never `[a-z0-9]`, so Devanagari and accented French survive (H4).

**Files:**
- Create: `src/stage1_normalize.py`
- Test: `src/tests/test_normalize.py`

**Interfaces:**
- Produces: `normalize_text(expr: pl.Expr) -> pl.Expr`; `normalize_country(expr) -> pl.Expr` (H9); `apply_abbrev(expr, mapping: dict[str, str]) -> pl.Expr`; `extract_numbers(addr_expr) -> tuple[pl.Expr, pl.Expr, pl.Expr]` returning (`digit_groups`, `postcode_guess`, `house_number`); `extract_name_numerals(name_expr) -> pl.Expr`; `strip_affixes(name: str, droppable_tails: frozenset[str], droppable_heads: frozenset[str]) -> tuple[str, str]` returning (`name_core`, `name_legal`).

- [ ] **Step 1: Write the failing tests (includes Review Focus 4)**

```python
# src/tests/test_normalize.py
import polars as pl
from src.stage1_normalize import (normalize_text, normalize_country, apply_abbrev,
                                  extract_numbers, extract_name_numerals, strip_affixes)

def _norm(values):
    return pl.DataFrame({"x": values}).select(normalize_text(pl.col("x")))["x"].to_list()

def test_accents_case_and_punctuation():
    assert _norm(["Café  MÜLLER, S.A.!"]) == ["cafe muller s a"]

def test_ampersand_becomes_and():
    assert _norm(["Smith & Sons"]) == ["smith and sons"]

def test_digits_are_kept():
    assert _norm(["Shop 24/7 #12"]) == ["shop 24 7 12"]

def test_non_latin_script_is_not_destroyed():
    out = _norm(["शर्मा ट्रेडर्स"])[0]
    assert out and out != "" and "  " not in out

def test_country_normalization_merges_only_identical_forms():
    df = pl.DataFrame({"c": ["  France ", "france", "FRANCE", "FR", "Indé", None]})
    got = df.select(normalize_country(pl.col("c")))["c"].to_list()
    assert got[:3] == ["france", "france", "france"]
    assert got[3] == "fr"          # never auto-merged with "france"
    assert got[5] == ""            # missing country is its own open-set value

def test_abbrev_map_applies_per_token_only():
    df = pl.DataFrame({"x": ["acme limited company", "unlimited co"]})
    got = df.select(apply_abbrev(pl.col("x"), {"limited": "ltd", "company": "co"}))["x"].to_list()
    assert got == ["acme ltd co", "unlimited co"]     # "unlimited" untouched

def test_number_extraction():
    df = pl.DataFrame({"a": ["12 mg road bengaluru 560001", "no digits here", "45a 1234"]})
    dg, pc, hn = extract_numbers(pl.col("a"))
    out = df.select(dg.alias("dg"), pc.alias("pc"), hn.alias("hn"))
    assert out["dg"].to_list() == [["12", "560001"], [], ["45", "1234"]]
    assert out["pc"].to_list() == ["560001", None, "1234"]   # last 5-or-6 group; 1234 is 4 -> None
    assert out["hn"].to_list() == ["12", None, "45"]

def test_postcode_requires_five_or_six_digits():
    df = pl.DataFrame({"a": ["plot 7 sector 9"]})
    _, pc, _ = extract_numbers(pl.col("a"))
    assert df.select(pc)["a"].to_list() == [None]

def test_roman_numerals_and_digits_in_name():
    df = pl.DataFrame({"n": ["phase ii store 7", "ivory tower", "unit xx"]})
    got = df.select(extract_name_numerals(pl.col("n")))["n"].to_list()
    assert got[0] == ["7", "ii"] or got[0] == ["ii", "7"]
    assert got[1] == []            # "ivory" must not match "iv"
    assert got[2] == ["xx"]

def test_strip_affixes_removes_longest_tail_repeatedly():
    core, legal = strip_affixes("acme traders pvt ltd", frozenset({"pvt ltd", "ltd"}), frozenset())
    assert core == "acme traders" and legal == "pvt ltd"

def test_strip_affixes_removes_head_once():
    core, legal = strip_affixes("ms acme ltd", frozenset({"ltd"}), frozenset({"ms"}))
    assert core == "acme" and "ms" in legal and "ltd" in legal

def test_name_entirely_legal_suffix_falls_back_to_full_name():
    # Review Focus 4: stripping must never produce an empty core.
    core, legal = strip_affixes("limited", frozenset({"limited"}), frozenset())
    assert core == "limited"
    core2, _ = strip_affixes("sarl", frozenset({"sarl"}), frozenset({"sarl"}))
    assert core2 == "sarl"
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_normalize.py -v`
Expected: FAIL (module missing).

- [ ] **Step 3: Implement `src/stage1_normalize.py`**

```python
"""Stage 1 normalization. Only language-independent logic plus small config word lists,
so it behaves the same on a country never seen in train (H4)."""
from __future__ import annotations
import polars as pl

# Unicode classes, not [a-z0-9]: Devanagari and accented Latin must survive.
NON_ALNUM = r"[^\p{L}\p{N}]+"
COMBINING_MARKS = r"\p{M}+"
ROMAN_I_TO_XX = (r"(?:xx|xix|xviii|xvii|xvi|xv|xiv|xiii|xii|xi|x|ix|viii|vii|vi|v|iv|iii|ii|i)")

def normalize_text(expr: pl.Expr) -> pl.Expr:
    """NFKD, drop combining marks, casefold, & -> and, non-alphanumeric -> space, collapse."""
    return (expr.fill_null("")
            .str.normalize("NFKD")
            .str.replace_all(COMBINING_MARKS, "")
            .str.to_lowercase()
            .str.replace_all("&", " and ")
            .str.replace_all(NON_ALNUM, " ")
            .str.strip_chars()
            .str.replace_all(r"\s+", " "))

def normalize_country(expr: pl.Expr) -> pl.Expr:
    """H9: trim, collapse, casefold, strip accents. Values that become identical merge;
    nothing else is merged automatically ("fr" stays distinct from "france")."""
    return (expr.fill_null("")
            .str.normalize("NFKD")
            .str.replace_all(COMBINING_MARKS, "")
            .str.to_lowercase()
            .str.strip_chars()
            .str.replace_all(r"\s+", " "))

def apply_abbrev(expr: pl.Expr, mapping: dict[str, str]) -> pl.Expr:
    """Whole-token replacement, applied identically to both sides so direction cannot matter."""
    out = expr
    for src, dst in sorted(mapping.items()):
        out = out.str.replace_all(rf"(?<![\p{{L}}\p{{N}}]){src}(?![\p{{L}}\p{{N}}])", dst)
    return out.str.replace_all(r"\s+", " ").str.strip_chars()

def extract_numbers(addr: pl.Expr) -> tuple[pl.Expr, pl.Expr, pl.Expr]:
    groups = addr.fill_null("").str.extract_all(r"\d+")
    digit_groups = groups.alias("digit_groups")
    postcode = (groups.list.eval(pl.element().filter(pl.element().str.len_chars().is_in([5, 6])))
                .list.last().alias("postcode_guess"))
    house = (groups.list.eval(pl.element().filter(pl.element().str.len_chars() <= 4))
             .list.first().alias("house_number"))
    return digit_groups, postcode, house

def extract_name_numerals(name: pl.Expr) -> pl.Expr:
    """Digits plus standalone roman numerals I-XX. Word boundaries stop 'ivory' matching 'iv'."""
    return name.fill_null("").str.extract_all(
        rf"(?<![\p{{L}}\p{{N}}])(?:\d+|{ROMAN_I_TO_XX})(?![\p{{L}}\p{{N}}])")

def strip_affixes(name: str, droppable_tails: frozenset[str],
                  droppable_heads: frozenset[str]) -> tuple[str, str]:
    """Strip droppable tail n-grams repeatedly, longest first, then heads once.
    Falls back to the full name if stripping would empty the core (G1.2)."""
    tokens = name.split()
    removed: list[str] = []
    changed = True
    while changed and tokens:
        changed = False
        for n in (3, 2, 1):                      # longest first
            if len(tokens) > n and " ".join(tokens[-n:]) in droppable_tails:
                removed = tokens[-n:] + removed
                tokens = tokens[:-n]
                changed = True
                break
    for n in (2, 1):                             # heads: once
        if len(tokens) > n and " ".join(tokens[:n]) in droppable_heads:
            removed = tokens[:n] + removed
            tokens = tokens[n:]
            break
    if not tokens:
        return name, " ".join(removed)            # fallback: never empty
    return " ".join(tokens), " ".join(removed)
```

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_normalize.py -v`
Expected: 12 passed. If `str.normalize` is unavailable in the installed Polars, implement NFKD via a `map_elements` fallback and note the slowdown in the run log.

- [ ] **Step 5: Commit and push**

```bash
git add src/stage1_normalize.py src/tests/test_normalize.py
git commit -m "feat: language-independent normalization primitives"
git push
```

---

### Task 6: Learned suffixes and prefixes (H4)

**Files:**
- Create: `src/stage1_suffixes.py`
- Test: `src/tests/test_suffixes.py`

**Interfaces:**
- Consumes: `normalize_text` output.
- Produces: `candidate_affixes(names: pl.DataFrame, cfg) -> pl.DataFrame` (`country`, `affix`, `position` in {tail, head}, `n_tokens`, `count`, `n_distinct_heads`); `score_droppability_labeled(cands, true_pairs) -> pl.DataFrame` (adds `droppability`, `droppable`); `score_droppability_unlabeled(cands, cfg) -> pl.DataFrame`; writes `artifacts/{split}/affixes.parquet`.

- [ ] **Step 1: Write the failing tests (includes Review Focus 3)**

```python
# src/tests/test_suffixes.py
import polars as pl
from src.stage1_suffixes import candidate_affixes, score_droppability_labeled, score_droppability_unlabeled

class C:  # minimal config stub mirroring cfg.stage1.suffix
    class stage1:
        class suffix:
            min_count, min_share = 2, 0.0005
            max_tail_tokens, max_head_tokens = 3, 2
            droppability_min = 0.3
            unlabeled_max_chars_per_token = 5
            unlabeled_min_distinct_heads = 2

def _names(rows):
    return pl.DataFrame({"country": [r[0] for r in rows], "name_norm": [r[1] for r in rows]})

def test_finds_frequent_tail_ngrams_per_country():
    df = _names([("india", "acme pvt ltd"), ("india", "beta pvt ltd"), ("india", "gamma pvt ltd"),
                 ("us", "delta llc"), ("us", "epsilon llc")])
    out = candidate_affixes(df, C)
    tails = set(out.filter(pl.col("position") == "tail")["affix"].to_list())
    assert "pvt ltd" in tails and "ltd" in tails and "llc" in tails
    india_only = out.filter((pl.col("country") == "india") & (pl.col("affix") == "llc"))
    assert india_only.height == 0          # counted per country, never pooled

def test_empty_country_is_processed_as_its_own_group():
    # Review Focus 3: country is an open set that includes "".
    df = _names([("", "alpha ltd"), ("", "beta ltd"), ("", "gamma ltd")])
    out = candidate_affixes(df, C)
    assert "" in set(out["country"].to_list())
    assert "ltd" in set(out.filter(pl.col("country") == "")["affix"].to_list())

def test_labeled_droppability_marks_asymmetric_affix_droppable():
    cands = pl.DataFrame({"country": ["india", "india"], "affix": ["ltd", "traders"],
                          "position": ["tail", "tail"], "n_tokens": [1, 1], "count": [9, 9],
                          "n_distinct_heads": [9, 9]})
    # "ltd" present on one side only in 4 of 5 pairs; "traders" always on both.
    pairs = pl.DataFrame({
        "country": ["india"] * 5,
        "s1_name": ["a ltd", "b ltd", "c ltd", "d ltd", "e traders"],
        "m_name":  ["a",     "b",     "c",     "d ltd", "e traders"]})
    out = score_droppability_labeled(cands, pairs)
    d = dict(zip(out["affix"].to_list(), out["droppable"].to_list()))
    assert d["ltd"] is True and d["traders"] is False

def test_unlabeled_rule_uses_length_and_head_diversity():
    cands = pl.DataFrame({"country": ["france"] * 2, "affix": ["sarl", "restaurant"],
                          "position": ["tail"] * 2, "n_tokens": [1, 1], "count": [50, 50],
                          "n_distinct_heads": [40, 40]})
    out = score_droppability_unlabeled(cands, C)
    d = dict(zip(out["affix"].to_list(), out["droppable"].to_list()))
    assert d["sarl"] is True            # <=5 chars/token, many distinct heads
    assert d["restaurant"] is False     # descriptor, too long
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_suffixes.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/stage1_suffixes.py`**

Count the last 1–3 and first 1–2 tokens of `name_norm` per country across all three sources. A candidate qualifies when `count >= max(cfg.min_count, cfg.min_share * n_names_in_country)`. For labeled countries, `droppability` = share of that country's true pairs where exactly one side's name contains the affix as its tail/head; droppable when `>= 0.3`. For countries with no labels, droppable when every token is at most `unlabeled_max_chars_per_token` characters **and** `n_distinct_heads >= unlabeled_min_distinct_heads`. Group by the normalized country column directly (no filtering, no country enumeration) so `""` and France are handled like any other value. Write `artifacts/{split}/affixes.parquet` with all candidates, their counts, droppability and the `droppable` flag, plus the top-50-per-country table the report needs.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_suffixes.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit and push**

```bash
git add src/stage1_suffixes.py src/tests/test_suffixes.py
git commit -m "feat: learned droppable affixes per country, labeled and unlabeled rules"
git push
```

---

### Task 7: Address tiers, name commonness, and `norm.parquet`

**Files:**
- Create: `src/stage1_address_quality.py`
- Modify: `src/stage1_normalize.py` (add `run(cfg, split, mode)` assembling the full frame)
- Test: `src/tests/test_address_quality.py`

**Interfaces:**
- Produces: `assign_tier(addr_norm, house_number, postcode_guess, cfg) -> pl.Expr` returning `empty|vague|partial|clear`; `has_landmark(addr_norm, words) -> pl.Expr`; `content_token_count(addr_norm, words, country) -> pl.Expr`; `add_name_freq(df) -> pl.DataFrame` adding `name_freq`, `name_freq_s1`. `run` writes `artifacts/{split}/norm.parquet` with exactly the columns in spec section 8.

- [ ] **Step 1: Write the failing tests**

```python
# src/tests/test_address_quality.py
import polars as pl
from src.stage1_address_quality import assign_tier, add_name_freq

class C:
    class stage1:
        landmark_words = ["near", "opp", "behind", "beside", "next", "adjacent",
                          "facing", "front", "pres", "cote", "face", "derriere"]
        class tier:
            vague_max_content_tokens = 3
            clear_min_content_tokens = 3
            clear_min_content_tokens_no_postcode = 5

def _tier(rows):
    df = pl.DataFrame({"address_norm": [r[0] for r in rows],
                       "house_number": [r[1] for r in rows],
                       "postcode_guess": [r[2] for r in rows],
                       "country": [r[3] for r in rows]})
    return df.select(assign_tier(df, C).alias("t"))["t"].to_list()

def test_empty_address_is_empty_tier():
    assert _tier([("", None, None, "us"), (None, None, None, "us")]) == ["empty", "empty"]

def test_landmark_without_digits_is_vague():
    assert _tier([("near big bazaar mall road", None, None, "india")]) == ["vague"]

def test_few_content_tokens_without_digits_is_vague():
    assert _tier([("mg road", None, None, "india")]) == ["vague"]

def test_house_number_with_postcode_is_clear():
    assert _tier([("12 mg road bengaluru 560001", "12", "560001", "india")]) == ["clear"]

def test_house_number_with_five_content_tokens_and_no_postcode_is_clear():
    assert _tier([("12 rue de la paix centre ville paris", "12", None, "france")]) == ["clear"]

def test_everything_else_is_partial():
    assert _tier([("plot 9 sector 4", "9", None, "india")]) == ["partial"]

def test_country_name_is_not_a_content_token():
    # "france" must not push a thin address over the content-token thresholds.
    assert _tier([("rue france", None, None, "france")]) == ["vague"]

def test_name_freq_counts_within_country_and_s1_only():
    df = pl.DataFrame({
        "entity_id": ["S1-1", "S2-1", "S3-1", "S1-2", "S1-3"],
        "source":    [1, 2, 3, 1, 1],
        "country":   ["us", "us", "us", "us", "india"],
        "name_core": ["acme", "acme", "acme", "acme", "acme"]})
    out = add_name_freq(df).sort("entity_id")
    row = out.filter(pl.col("entity_id") == "S1-1").row(0, named=True)
    assert row["name_freq"] == 4        # all sources, us only
    assert row["name_freq_s1"] == 2     # S1-1 and S1-2
    india = out.filter(pl.col("entity_id") == "S1-3").row(0, named=True)
    assert india["name_freq"] == 1
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_address_quality.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the tier logic and `name_freq`**

Tier order matters: check `empty` first, then `clear`, then `vague`, then `partial`, using `pl.when/then/otherwise`. Content tokens exclude landmark words and the country name token(s). `clear` requires a `house_number`, at least `clear_min_content_tokens` content tokens, and either a `postcode_guess` or at least `clear_min_content_tokens_no_postcode` content tokens. `vague` requires no digits and either a landmark word or at most `vague_max_content_tokens` content tokens. `add_name_freq` groups by (`country`, `name_core`) over all sources for `name_freq` and over `source == 1` only for `name_freq_s1`, then joins back.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_address_quality.py -v`
Expected: 8 passed.

- [ ] **Step 5: Run Stage 1 on both splits**

```bash
python -m src.run --stage 1 --split train --mode full
python -m src.run --stage 1 --split test  --mode full
python -c "import polars as pl; print(pl.scan_parquet('artifacts/test/norm.parquet').select(pl.len()).collect())"
```

Expected: `norm.parquet` row count equals the sum of the three raw files per split (12,527,043 train / 11,702,136 test).

- [ ] **Step 6: Commit and push**

```bash
git add src/stage1_address_quality.py src/stage1_normalize.py src/tests/test_address_quality.py
git commit -m "feat: address tiers, name commonness, norm.parquet assembly"
git push
```

---

### Task 8: Stage 1 verify (gates G1.1–G1.4)

**Files:**
- Create: `src/verify/verify_stage1.py`
- Test: `src/tests/test_verify_stage1.py`

**Interfaces:**
- Produces: `build_hard_negatives(norm, gt_links, split_df, cfg, n=5) -> pl.DataFrame`; `roc_auc(pos: list[float], neg: list[float]) -> float`; `verify(cfg, mode)`.

- [ ] **Step 1: Write the failing tests**

```python
# src/tests/test_verify_stage1.py
from src.verify.verify_stage1 import roc_auc

def test_auc_is_one_for_perfect_separation():
    assert roc_auc([90.0, 95.0], [10.0, 20.0]) == 1.0

def test_auc_is_half_for_identical_distributions():
    assert roc_auc([50.0, 50.0], [50.0, 50.0]) == 0.5

def test_auc_is_zero_when_reversed():
    assert roc_auc([10.0], [90.0]) == 0.0
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_verify_stage1.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the verify**

`roc_auc` via the rank-sum identity (ties counted as half), no sklearn dependency needed. Hard negatives: for each `val` S1 entity, 5 random (seed 42) S2/S3 records in the same country sharing at least one `name_norm` token, excluding true matches — build with a token-explode join in Polars, capped per entity. Gate rows:

| Gate | Threshold | Measured |
| --- | --- | --- |
| G1.1 | exact | rows in vs rows out per source |
| G1.2 | below 0.5% | share of names where stripping would empty `name_core` |
| G1.3 | normalized AUC >= raw AUC - 0.002, for name and address | rapidfuzz `token_set_ratio` AUC on raw vs normalized name, raw vs normalized address, and `name_core` |
| G1.4 | at least 99.9% | share of true pairs with equal normalized country — **if lower, stop: country cannot be a hard filter** |

G1.4 is the load-bearing one: every retriever in Stage 2 searches within a country, so a failure here invalidates the whole Stage 2 design. Also write the report-only metrics from spec section 8 (exact-equality rates, affix tables, tier distributions, the H5 table with 100 examples, postcode and house-number status tables, name commonness, test-only-country examples).

- [ ] **Step 4: Run the tests, then the verify, and check every gate**

```bash
python -m pytest src/tests/test_verify_stage1.py -v
python -m src.run --verify 1 --mode dev
python -m src.run --verify 1 --mode full
cat reports/stage1_gates_full.md
```

Expected: 3 passed; G1.1–G1.4 PASS. On any FAIL write `reports/BLOCKERS.md` and stop.

- [ ] **Step 5: Commit and push**

```bash
git add src/verify/verify_stage1.py src/tests/test_verify_stage1.py reports/
git commit -m "feat: stage 1 gates G1.1-G1.4 with AUC and country-equality checks"
git push
```

---

### Task 9: Stage 2 vectorizers

**Files:**
- Create: `src/stage2_vectorize.py`
- Test: `src/tests/test_vectorize.py`

**Interfaces:**
- Consumes: `artifacts/{split}/norm.parquet`.
- Produces: `fit_country_vectorizers(names: list[str], addrs: list[str], cfg) -> CountryVectorizers` where `CountryVectorizers` has `.name_vec`, `.addr_vec`, `.backend: str` ("tfidf" or "hashing"), `.transform_name(list[str]) -> csr_matrix`, `.transform_addr(...)`, `.transform_combined(names, addrs, empty_addr_mask) -> csr_matrix`; `iter_countries(split: str) -> Iterator[str]` yielding every distinct normalized country in `norm.parquet`, sorted.

- [ ] **Step 1: Write the failing tests (includes Review Focus 3)**

```python
# src/tests/test_vectorize.py
import numpy as np, pytest
from src.stage2_vectorize import fit_country_vectorizers

class C:
    class stage2:
        ngram_range = [3, 3]
        analyzer = "char_wb"
        min_df = 2
        hashing_fallback_features = 4096
        vocab_max_features = 1_000_000

NAMES = ["acme traders", "acme trader", "beta foods", "gamma shop", "acme traders"]
ADDRS = ["12 mg road", "12 mg rd", "9 park ave", "", "12 mg road"]

def test_combined_dot_product_equals_mean_of_field_cosines():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    mask = [not a for a in ADDRS]
    comb = v.transform_combined(NAMES, ADDRS, mask)
    n = v.transform_name(NAMES); a = v.transform_addr(ADDRS)
    got = (comb[0] @ comb[1].T).toarray()[0, 0]
    want = 0.5 * (n[0] @ n[1].T).toarray()[0, 0] + 0.5 * (a[0] @ a[1].T).toarray()[0, 0]
    assert got == pytest.approx(want, abs=1e-6)

def test_empty_address_gets_a_zero_vector():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    a = v.transform_addr(ADDRS)
    assert a[3].nnz == 0            # ADDRS[3] is ""

def test_matrices_are_float32_and_l2_normalised():
    v = fit_country_vectorizers(NAMES, ADDRS, C)
    n = v.transform_name(NAMES)
    assert n.dtype == np.float32
    norms = np.sqrt(n.multiply(n).sum(axis=1)).A1
    assert np.allclose(norms[norms > 0], 1.0, atol=1e-5)

def test_hashing_fallback_when_vocabulary_too_large():
    class Small(C):
        class stage2(C.stage2):
            vocab_max_features = 5      # force the fallback
    v = fit_country_vectorizers(NAMES, ADDRS, Small)
    assert v.backend == "hashing"
    assert v.transform_name(NAMES).dtype == np.float32

def test_single_record_country_does_not_crash():
    # min_df=2 can empty the vocabulary; a one-record country must still vectorize.
    v = fit_country_vectorizers(["solo shop"], ["1 st"], C)
    assert v.transform_combined(["solo shop"], ["1 st"], [False]).shape[0] == 1
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_vectorize.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/stage2_vectorize.py`**

```python
"""Per-country char-3-gram TF-IDF. Fit on S1+S2+S3 of that country together, so both
sides of a comparison live in one vector space."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import scipy.sparse as sp
from sklearn.feature_extraction.text import TfidfVectorizer, HashingVectorizer, TfidfTransformer
from sklearn.preprocessing import normalize

SQRT_HALF = float(np.sqrt(0.5))

@dataclass
class CountryVectorizers:
    name_vec: object
    addr_vec: object
    backend: str

    def _tx(self, vec, texts: list[str]) -> sp.csr_matrix:
        m = vec.transform(texts)
        if isinstance(vec, tuple):                      # (hashing, tfidf) pair
            m = vec[1].transform(vec[0].transform(texts))
        return normalize(m.astype(np.float32), norm="l2", copy=False).tocsr()

    def transform_name(self, texts: list[str]) -> sp.csr_matrix:
        return self._tx(self.name_vec, texts)

    def transform_addr(self, texts: list[str]) -> sp.csr_matrix:
        return self._tx(self.addr_vec, texts)

    def transform_combined(self, names: list[str], addrs: list[str],
                           empty_addr_mask: list[bool]) -> sp.csr_matrix:
        """hstack(sqrt(0.5)*name, sqrt(0.5)*addr): the dot product of two combined vectors
        equals the average of the name cosine and the address cosine, so one search
        covers both fields. Empty addresses contribute a zero block."""
        n = self.transform_name(names)
        a = self.transform_addr(addrs)
        if any(empty_addr_mask):
            keep = sp.diags((~np.asarray(empty_addr_mask)).astype(np.float32))
            a = keep @ a
        return sp.hstack([n * SQRT_HALF, a * SQRT_HALF], format="csr", dtype=np.float32)

def _fit_one(texts: list[str], cfg, field: str):
    kwargs = dict(analyzer=cfg.stage2.analyzer,
                  ngram_range=tuple(cfg.stage2.ngram_range), dtype=np.float32)
    try:
        tf = TfidfVectorizer(min_df=cfg.stage2.min_df, sublinear_tf=True, **kwargs)
        tf.fit(texts)
        if len(tf.vocabulary_) > cfg.stage2.vocab_max_features:
            raise MemoryError("vocabulary too large")
        return tf, "tfidf"
    except (ValueError, MemoryError):
        # ValueError: min_df pruned every term (tiny country). MemoryError: too big.
        hv = HashingVectorizer(n_features=cfg.stage2.hashing_fallback_features,
                               alternate_sign=False, norm=None, **kwargs)
        tt = TfidfTransformer(sublinear_tf=True).fit(hv.transform(texts))
        return (hv, tt), "hashing"

def fit_country_vectorizers(names: list[str], addrs: list[str], cfg) -> CountryVectorizers:
    nv, nb = _fit_one(names, cfg, "name")
    av, ab = _fit_one([a or "" for a in addrs], cfg, "addr")
    return CountryVectorizers(nv, av, "hashing" if "hashing" in (nb, ab) else "tfidf")
```

Record the chosen `backend` per country and field in `reports/stage2_metrics_*.json` under `stage2.backend_by_country`, as the spec requires.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_vectorize.py -v`
Expected: 5 passed.

- [ ] **Step 5: Commit and push**

```bash
git add src/stage2_vectorize.py src/tests/test_vectorize.py
git commit -m "feat: per-country tfidf vectorizers with hashing fallback"
git push
```

---

### Task 10: Retrievers R1–R4

Per country, chunked top-k. Each chunk's hits are appended to a Parquet part immediately so peak RAM stays at roughly one chunk's similarity block, not the whole result.

**Files:**
- Create: `src/stage2_search.py`
- Test: `src/tests/test_search.py`

**Interfaces:**
- Consumes: `CountryVectorizers`, `norm.parquet`.
- Produces: `topk(queries: csr_matrix, pool: csr_matrix, k: int, threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]` returning (query row index, pool col index, cosine); `run_retriever(rid: str, ...) -> Path` writing `artifacts/{split}/search/{rid}/country=<c>/part.parquet`; `run(cfg, split, mode) -> dict`.

- [ ] **Step 1: Write the failing tests (includes Review Focus 5)**

```python
# src/tests/test_search.py
import numpy as np, scipy.sparse as sp
from sklearn.preprocessing import normalize
from src.stage2_search import topk

def _m(rows):
    return normalize(sp.csr_matrix(np.array(rows, dtype=np.float32)), norm="l2").tocsr()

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
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_search.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `src/stage2_search.py`**

```python
"""Retrievers R1-R4. All search is within one country; queries are chunked and each
chunk is flushed to Parquet so peak memory stays near one chunk."""
from __future__ import annotations
from pathlib import Path
import numpy as np, polars as pl, scipy.sparse as sp
from sparse_dot_topn import sp_matmul_topn
from src.io_utils import write_parquet

def topk(queries: sp.csr_matrix, pool: sp.csr_matrix, k: int,
         threads: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Top-k cosine per query row. Inputs must be L2-normalised, so the dot product
    is the cosine. Never materialises the full similarity matrix."""
    if queries.shape[0] == 0 or pool.shape[0] == 0:
        empty_i = np.empty(0, dtype=np.int64); empty_f = np.empty(0, dtype=np.float32)
        return empty_i, empty_i, empty_f
    k = min(k, pool.shape[0])
    sim = sp_matmul_topn(queries, pool.T, top_n=k, sort=True, n_threads=threads)
    sim = sim.tocoo()
    order = np.lexsort((-sim.data, sim.row))       # per query, descending cosine
    return sim.row[order], sim.col[order], sim.data[order].astype(np.float32)
```

`run` then, for each country in sorted order:
  1. Loads only that country's rows of `norm.parquet` (a predicate-pushdown `scan_parquet().filter()`), splitting S1 rows from the S2/S3 pool.
  2. Fits the vectorizers on all three sources of the country together (Task 9).
  3. Runs R1 (name, `k_name`), R2 (address, `k_addr`, **skipping S1 rows whose `addr_tier` is `empty`**), R3 (combined, `k_comb`) with S1 as queries in chunks of `query_chunk_rows`.
  4. Runs R4 with **every** S2/S3 record of the country as queries against all S1 records of the country at `k_reverse=5` — not only the query subset, because competing owners must be visible (H2). Writes `artifacts/{split}/reverse_top.parquet` (`cand_id`, `s1_id`, `cos_comb`, `rank`).
  5. Frees each matrix before the next retriever (`del` + explicit `gc.collect()`), and logs wall time and peak RSS per retriever per country.

In `dev` mode the pool is the true matches of the sampled queries plus a random 25% (seed 42) of the other S2/S3 records in their countries, and every dev-mode metrics JSON carries `"mode_note": "dev numbers are optimistic: reduced distractor pool"`.

Search at the **largest k in the tuning grid once**, storing ranks, so smaller k and `K_total` values are evaluated later from the stored ranks in DuckDB without re-searching.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_search.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run Stage 2 search in dev mode and project the full runtime (gate G2.5)**

```bash
python -m src.run --stage 2 --split train --mode dev
grep -A20 'stage2' reports/run_log.md | tail -25
```

Record the projection: per-country seconds per 100k queries, scaled to 2.2M train S1 and 1.73M test S1, plus the R4 pass over 10.3M/10.0M pool records. Write it into `reports/stage2_projection.md` **before** starting the full run, as G2.5 requires. If the projection exceeds a few hours, reduce `k_*` or raise `min_df` and record the change.

- [ ] **Step 6: Commit and push**

```bash
git add src/stage2_search.py src/tests/test_search.py reports/stage2_projection.md
git commit -m "feat: retrievers R1-R4 with chunked streaming top-k search"
git push
```

---

### Task 11: Merge and cap to `K_total`

**Files:**
- Create: `src/stage2_merge.py`
- Test: `src/tests/test_merge.py`

**Interfaces:**
- Consumes: the per-retriever Parquet parts and `reverse_top.parquet`.
- Produces: `merge_candidates(hits: pl.DataFrame, cfg) -> pl.DataFrame` with columns `s1_id`, `cand_id`, `cand_source`, `country`, `cos_name`, `cos_addr`, `cos_comb`, `rank_r1`, `rank_r2`, `rank_r3`, `hit_r4`, `rev_rank`, `final_rank`; writes `artifacts/{split}/candidates.parquet` (partitioned by country) with the config hash in Parquet metadata, and for test also `output/candidate_pairs.tsv`.

- [ ] **Step 1: Write the failing tests**

```python
# src/tests/test_merge.py
import polars as pl
from src.stage2_merge import merge_candidates

class C:
    class stage2:
        k_total = 5
        hard_cap = 8
        keep_top_per_retriever = 2

def _hits(rows):
    return pl.DataFrame(rows, schema={
        "s1_id": pl.Utf8, "cand_id": pl.Utf8, "cand_source": pl.Int8, "country": pl.Utf8,
        "cos_name": pl.Float32, "cos_addr": pl.Float32, "cos_comb": pl.Float32,
        "rank_r1": pl.Int32, "rank_r2": pl.Int32, "rank_r3": pl.Int32,
        "hit_r4": pl.Boolean, "rev_rank": pl.Int32}, orient="row")

def test_union_deduplicates_pairs_found_by_several_retrievers():
    rows = [("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, 1, None, 1, False, None),
            ("S1-1", "S2-1", 2, "us", 0.9, 0.8, 0.85, None, 2, None, False, None)]
    out = merge_candidates(_hits(rows), C)
    assert out.height == 1
    row = out.row(0, named=True)
    assert row["rank_r1"] == 1 and row["rank_r2"] == 2      # provenance merged, not lost

def test_cap_keeps_top_per_retriever_and_every_r4_hit():
    rows = [("S1-1", f"S2-{i}", 2, "us", 0.9 - i / 100, 0.5, 0.9 - i / 100,
             i + 1, None, None, False, None) for i in range(10)]
    rows.append(("S1-1", "S3-99", 3, "us", 0.1, 0.1, 0.1, None, None, None, True, 1))
    out = merge_candidates(_hits(rows), C)
    assert out.height <= C.stage2.hard_cap
    ids = set(out["cand_id"].to_list())
    assert "S3-99" in ids                     # R4 hit survives despite a low cosine
    assert {"S2-0", "S2-1"} <= ids            # top 2 of R1 always kept

def test_final_rank_is_dense_and_ordered_by_cos_comb():
    rows = [("S1-1", "S2-1", 2, "us", 0.5, 0.5, 0.50, 2, None, None, False, None),
            ("S1-1", "S2-2", 2, "us", 0.9, 0.9, 0.90, 1, None, None, False, None)]
    out = merge_candidates(_hits(rows), C).sort("final_rank")
    assert out["cand_id"].to_list() == ["S2-2", "S2-1"]
    assert out["final_rank"].to_list() == [1, 2]

def test_output_is_deterministic():
    rows = [("S1-1", f"S2-{i}", 2, "us", 0.5, 0.5, 0.5, 1, None, None, False, None)
            for i in range(6)]
    assert merge_candidates(_hits(rows), C).equals(merge_candidates(_hits(rows), C))
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_merge.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the merge**

Group hits by (`s1_id`, `cand_id`), coalescing the provenance columns (min non-null rank per retriever, `hit_r4` = any). Mark as protected: the top `keep_top_per_retriever` of each forward retriever by its own rank, and every R4 hit. Fill the remainder up to `k_total` by `cos_comb` descending, ties broken by `cand_id` for determinism. Enforce `hard_cap`. Compute `cos_name`, `cos_addr` and `cos_comb` for **every** kept pair, including pairs a retriever did not return, so caps can be re-evaluated later without searching again — do this by transforming the kept pairs' vectors per country and taking row-wise dot products in blocks. Write partitioned by country with `{"config_hash": cfg.hash}` in the Parquet key-value metadata (G2.4).

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_merge.py -v`
Expected: 4 passed.

- [ ] **Step 5: Run the full train and test searches**

```bash
python -m src.run --stage 2 --split train --mode full   # fit + val S1 together (H7)
python -m src.run --stage 2 --split test  --mode full
```

Stage 2 runs on the **whole** train split, not only `val`, so Phase B trains on candidates made by identical code and config.

- [ ] **Step 6: Commit and push**

```bash
git add src/stage2_merge.py src/tests/test_merge.py
git commit -m "feat: candidate merge, provenance coalescing and K_total cap"
git push
```

---

### Task 12: Stage 2 verify — recall and gates G2.1–G2.5

The single most important number in Phase A: recall caps everything Phase B can achieve.

**Files:**
- Create: `src/verify/verify_stage2.py`
- Test: `src/tests/test_verify_stage2.py`

**Interfaces:**
- Consumes: `candidates.parquet`, `gt_links.parquet`, `gt_entities.parquet`, `split.parquet`, `reverse_top.parquet`.
- Produces: `pair_recall(candidates, gt_links, val_ids) -> float`; `entity_recall(...) -> dict` with keys `all_retrieved`, `some_retrieved`, `none_retrieved`; `recall_at_k(candidates, gt_links, val_ids, k) -> float`; `verify(cfg, mode)`.

- [ ] **Step 1: Write the failing tests**

```python
# src/tests/test_verify_stage2.py
import polars as pl
from src.verify.verify_stage2 import pair_recall, entity_recall, recall_at_k

CANDS = pl.DataFrame({
    "s1_id":  ["S1-1", "S1-1", "S1-2", "S1-2"],
    "cand_id": ["S2-1", "S2-9", "S3-5", "S2-7"],
    "final_rank": [1, 2, 1, 2]})
GT = pl.DataFrame({
    "s1_id":  ["S1-1", "S1-1", "S1-2", "S1-3"],
    "match_id": ["S2-1", "S2-2", "S3-5", "S2-8"]})
VAL = ["S1-1", "S1-2", "S1-3"]

def test_pair_recall_counts_only_true_pairs_present_in_candidates():
    # S1-1: S2-1 found, S2-2 missed. S1-2: S3-5 found. S1-3: no candidates at all.
    assert pair_recall(CANDS, GT, VAL) == 2 / 4

def test_entity_recall_buckets():
    out = entity_recall(CANDS, GT, VAL)
    assert out["all_retrieved"] == 1 / 3      # only S1-2 has all its matches
    assert out["some_retrieved"] == 2 / 3     # S1-1 and S1-2
    assert out["none_retrieved"] == 1 / 3     # S1-3 is guaranteed to score 0

def test_recall_at_k_uses_stored_ranks_without_researching():
    assert recall_at_k(CANDS, GT, VAL, k=1) == 2 / 4   # ranks 1 only: S2-1, S3-5
    assert recall_at_k(CANDS, GT, VAL, k=2) == 2 / 4

def test_entity_with_no_true_matches_is_excluded_from_recall():
    gt_with_singleton = GT                     # singletons contribute no links
    assert pair_recall(CANDS, gt_with_singleton, VAL + ["S1-4"]) == 2 / 4
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_verify_stage2.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the recall functions and gate table**

Recall is a DuckDB left join of `gt_links` (restricted to `val` S1 entities) against `candidates`, counting matched rows over total links — never a Python loop over 7.6M links. Gate rows:

| Gate | Threshold | Measured |
| --- | --- | --- |
| G2.1 | 0 violations | every query S1 has a row (possibly empty); all IDs exist; no duplicate (`s1_id`,`cand_id`); candidate country == S1 country |
| G2.2 | PASS >= 0.97; WARN 0.95–0.97; FAIL < 0.95 | `pair_recall` on `val`, full mode |
| G2.3 | mean <= `k_total`; max <= `k_total` + R4 hits; hard cap 150 | candidates per S1 |
| G2.4 | hashes equal | Parquet metadata `config_hash` of train vs test `candidates.parquet` |
| G2.5 | full test run completes; projection reported | `reports/stage2_projection.md` vs actual |

G2.2 at 0.95–0.97 is a WARN: continue and flag it in the report. Below 0.95, stop. A recall of exactly 1.000 is a leakage signal — check whether `val` S1 records leaked into the pool as their own candidates, and say so in the report either way.

Then write every report-only metric from spec section 9 to `reports/stage2_metrics_full.json` and `reports/stage2_samples/recall_curve.csv`: the recall curve at `K_total` 10/25/50/100/150 per retriever and for the union (computed from stored ranks, no re-search); entity-level recall; recall by country, source, match-count bucket, match `addr_tier`, `name_freq` bucket, postcode status; unique contribution per retriever (H6) and pairs missed by all; missed-pair cosine distributions with 200 examples; reduction ratio; singleton preview (H1); the R4 owner check (H2); dense-address distribution (H3); tie mass (H8); test-split drift per country including test-only countries (H4).

- [ ] **Step 4: Run the tests, then the verify, and check every gate**

```bash
python -m pytest src/tests/test_verify_stage2.py -v
python -m src.run --verify 2 --mode full
cat reports/stage2_gates_full.md
column -s, -t reports/stage2_samples/recall_curve.csv
```

Expected: 4 passed; G2.1–G2.5 resolved. Published reference points: another team reported about 96.7% recall at about 75 candidates, so a full-mode union recall in the 0.96–0.98 band at `K_total=100` is the expected order of magnitude. A number far above that deserves a leakage check before it is believed.

- [ ] **Step 5: Commit and push**

```bash
git add src/verify/verify_stage2.py src/tests/test_verify_stage2.py reports/
git commit -m "feat: stage 2 recall gates G2.1-G2.5 and retrieval diagnostics"
git push
```

---

### Task 13: Stage 2b scores and decision rules

**Files:**
- Create: `src/stage2b_baseline.py`
- Test: `src/tests/test_baseline.py`

**Interfaces:**
- Consumes: `candidates.parquet`, `norm.parquet`, `src.metrics`.
- Produces: `score_pairs(pairs: pl.DataFrame, which: str) -> pl.DataFrame` adding a `score` column for `which` in {"S_A","S_B"}; `apply_d1(scored, t) -> dict[str, set[str]]`; `apply_d2(scored, t1, t2, a) -> dict[str, set[str]]`; `apply_d3(scored, t1, t2, a) -> dict[str, set[str]]`; `tune(scored, truth, singletons, cfg) -> pl.DataFrame` (one row per score/rule combination with its best parameters and `f05_breakdown`).

- [ ] **Step 1: Write the failing tests (includes Review Focus 5)**

```python
# src/tests/test_baseline.py
import polars as pl
from src.stage2b_baseline import score_pairs, apply_d1, apply_d2, apply_d3

def _scored(rows):
    return pl.DataFrame(rows, schema={"s1_id": pl.Utf8, "cand_id": pl.Utf8,
                                      "score": pl.Float64}, orient="row")

def test_s_b_uses_name_only_when_either_address_is_empty():
    pairs = pl.DataFrame({
        "s1_id": ["S1-1", "S1-2"], "cand_id": ["S2-1", "S2-2"],
        "name_core_s1": ["acme traders", "beta foods"],
        "name_core_cand": ["acme traders", "beta foods"],
        "address_norm_s1": ["12 mg road", ""],          # second pair: empty S1 address
        "address_norm_cand": ["12 mg road", "9 park ave"],
        "cos_comb": [0.9, 0.9]})
    out = score_pairs(pairs, "S_B")
    assert out["score"][0] == 1.0     # both fields identical
    assert out["score"][1] == 1.0     # name-only fallback, address ignored

def test_d1_keeps_everything_at_or_above_threshold():
    s = _scored([("S1-1", "S2-1", 0.80), ("S1-1", "S2-2", 0.50)])
    assert apply_d1(s, 0.60) == {"S1-1": {"S2-1"}}

def test_d1_returns_empty_set_for_entity_with_no_candidate_above_threshold():
    s = _scored([("S1-1", "S2-1", 0.10)])
    assert apply_d1(s, 0.60) == {"S1-1": set()}

def test_d2_requires_top_threshold_then_relative_and_absolute_for_extras():
    s = _scored([("S1-1", "S2-1", 0.90), ("S1-1", "S2-2", 0.85), ("S1-1", "S2-3", 0.60)])
    # t1=0.80 admits the top; extras need score>=t2 (0.70) AND >=a*top (0.90*0.90=0.81)
    assert apply_d2(s, t1=0.80, t2=0.70, a=0.90) == {"S1-1": {"S2-1", "S2-2"}}

def test_d2_emits_empty_when_top_score_below_t1():
    s = _scored([("S1-1", "S2-1", 0.50)])
    assert apply_d2(s, t1=0.80, t2=0.70, a=0.90) == {"S1-1": set()}

def test_d3_assigns_each_record_to_its_best_scoring_s1_only():
    s = _scored([("S1-1", "S2-1", 0.90), ("S1-2", "S2-1", 0.95)])
    out = apply_d3(s, t1=0.80, t2=0.70, a=0.90)
    assert out["S1-1"] == set() and out["S1-2"] == {"S2-1"}

def test_every_query_entity_appears_in_the_result_even_with_no_candidates():
    # Review Focus 5: an S1 with an empty address still needs an output row.
    s = _scored([("S1-1", "S2-1", 0.90)])
    out = apply_d1(s, 0.60, all_s1=["S1-1", "S1-empty"])
    assert "S1-empty" in out and out["S1-empty"] == set()
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_baseline.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the scores and rules**

`S_A` = `cos_comb` straight from the candidate file. `S_B` = mean of rapidfuzz `token_set_ratio` on `name_core` and on `address_norm`, divided by 100, falling back to the name score alone when either address is empty. Compute `S_B` with `rapidfuzz.process.cpdist` over the paired columns in blocks, `workers=-1`, not a Python loop.

All three rule functions take an optional `all_s1: list[str]` and return a dict containing **every** entity in it, so an entity whose candidates were all rejected still gets an empty set rather than vanishing. D3 is skipped entirely when Stage 0 set `flags.one_owner_unsafe` (multi-owner IDs exist) — record in the metrics JSON whether it ran and why.

`tune` walks the grid from `cfg.stage2b` (t from 0.30 to 0.95 step 0.025; t2 >= t1; a in {0.80, 0.90, 0.95}) on `val` full-mode candidates, scoring each combination with `macro_f05`, and returns the full results table plus the best of each score/rule pair with its `f05_breakdown` and per-country F0.5. Evaluate the grid against precomputed per-entity sorted score arrays so the 26 x 26 x 3 D2 grid is a cheap sweep rather than a re-scan of the candidate file.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_baseline.py -v`
Expected: 7 passed.

- [ ] **Step 5: Tune on val, full mode**

```bash
python -m src.run --stage 2b --split train --mode full
cat reports/stage2b_tuning.md
```

Expected: a results table for every score/rule combination. The all-empty baseline scores the singleton share (about 0.056, measured 0.0560 in the first 200k train rows); the best combination must clearly beat it (G2b.3).

- [ ] **Step 6: Commit and push**

```bash
git add src/stage2b_baseline.py src/tests/test_baseline.py reports/stage2b_tuning.md
git commit -m "feat: stage 2b scores S_A/S_B and decision rules D1-D3 with grid tuning"
git push
```

---

### Task 14: Submission files and gates G2b.1–G2b.3

**Files:**
- Modify: `src/stage2b_baseline.py` (add `write_submission`)
- Create: `src/verify/verify_stage2b.py`, `src/tests/test_outputs.py`

**Interfaces:**
- Produces: `write_submission(pred: dict[str, set[str]], all_s1: list[str], path: str, header: tuple[str, str]) -> None`; `verify(cfg, mode)` running the official validator as a subprocess and parsing PASS/FAIL.

- [ ] **Step 1: Write the failing output-format tests**

```python
# src/tests/test_outputs.py
import subprocess, sys
from src.stage2b_baseline import write_submission

HEADER = ("source1_entity_id", "matched_entity_ids")

def test_format_has_no_spaces_quotes_or_duplicates(tmp_path):
    out = tmp_path / "m.tsv"
    write_submission({"S1-2": {"S3-9", "S2-1", "S2-1"}}, ["S1-1", "S1-2"], str(out), HEADER)
    lines = out.read_text().splitlines()
    assert lines[0] == "source1_entity_id\tmatched_entity_ids"
    body = dict(l.split("\t", 1) for l in lines[1:])
    assert body["S1-1"] == ""                       # singleton: empty field, row still present
    assert '"' not in body["S1-2"] and " " not in body["S1-2"]
    ids = body["S1-2"].split(",")
    assert len(ids) == len(set(ids)) == 2

def test_every_query_entity_gets_exactly_one_row(tmp_path):
    out = tmp_path / "m.tsv"
    all_s1 = [f"S1-{i}" for i in range(50)]
    write_submission({"S1-3": {"S2-1"}}, all_s1, str(out), HEADER)
    lines = out.read_text().splitlines()[1:]
    assert len(lines) == 50
    assert [l.split("\t")[0] for l in lines] == sorted(all_s1)   # sorted, deterministic

def test_output_is_byte_identical_on_rerun(tmp_path):
    a, b = tmp_path / "a.tsv", tmp_path / "b.tsv"
    pred = {"S1-1": {"S2-2", "S2-1"}}
    write_submission(pred, ["S1-1"], str(a), HEADER)
    write_submission(pred, ["S1-1"], str(b), HEADER)
    assert a.read_bytes() == b.read_bytes()

def test_matches_are_a_subset_of_candidates(tmp_path):
    # G2b.2 as a unit test: predictions may never introduce an ID absent from candidates.
    from src.verify.verify_stage2b import check_subset
    cands = {"S1-1": {"S2-1", "S2-2"}}
    assert check_subset({"S1-1": {"S2-1"}}, cands) == 0
    assert check_subset({"S1-1": {"S2-9"}}, cands) == 1
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_outputs.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement `write_submission` and `check_subset`**

```python
def write_submission(pred: dict[str, set[str]], all_s1: list[str], path: str,
                     header: tuple[str, str]) -> None:
    """One row per query S1, sorted; IDs comma-joined with no spaces, quotes or duplicates.
    An entity with no predictions still gets a row with an empty second field."""
    from pathlib import Path
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        fh.write(f"{header[0]}\t{header[1]}\n")
        for s1 in sorted(all_s1):
            fh.write(f"{s1}\t{','.join(sorted(pred.get(s1, ())))}\n")
```

`check_subset(pred, cands) -> int` returns the number of (entity, id) predictions absent from that entity's candidate list.

- [ ] **Step 4: Run the tests and confirm they pass**

Run: `python -m pytest src/tests/test_outputs.py -v`
Expected: 4 passed.

- [ ] **Step 5: Write both submission files and run the official validator**

Apply the overall best combination from Task 13 to the **test** candidates.

```bash
python -m src.run --stage 2b --split test --mode full
python -m src.run --verify 2b --mode full
python utils/validate_submission.py -m output/matching_results.tsv \
  -c output/candidate_pairs.tsv -t dataset/test
wc -l output/matching_results.tsv output/candidate_pairs.tsv
```

Expected: the validator prints `PASS — no blocking issues found. Safe to submit.`; both files have 1,732,546 lines (1,732,545 test S1 entities plus the header). `utils/validate_submission.py` stays unmodified. `--check-ids` loads all test S2/S3 IDs and needs several GB, so run it once if memory allows and record the result; a nonexistent ID only lowers the score and is not a submission gate.

Gates: G2b.1 validator prints PASS; G2b.2 zero subset violations; G2b.3 best `val` macro F0.5 clearly above the all-empty baseline (report both numbers).

- [ ] **Step 6: Run the whole test suite**

Run: `python -m pytest src/tests/ -v`
Expected: all tests pass (metric, config, CLI, ingest, normalize, suffixes, address quality, vectorize, search, merge, verify, baseline, outputs).

- [ ] **Step 7: Commit and push**

```bash
git add src/stage2b_baseline.py src/verify/verify_stage2b.py src/tests/test_outputs.py output/ reports/
git commit -m "feat: submission writing and stage 2b gates G2b.1-G2b.3 (validator PASS)"
git push
```

---

### Task 15: The Phase A report

**Files:**
- Create: `src/report.py`
- Test: `src/tests/test_report.py`

**Interfaces:**
- Consumes: every `reports/stage*_metrics_*.json` and `stage*_gates_*.md`.
- Produces: `merge_metrics(paths) -> dict`; `assemble(cfg) -> None` writing `reports/PHASE_A_REPORT.md` and `reports/phase_a_metrics.json`.

- [ ] **Step 1: Write the failing tests**

```python
# src/tests/test_report.py
from src.report import merge_metrics, fmt_count, fmt_ratio

def test_counts_get_thousands_separators_and_ratios_three_decimals():
    assert fmt_count(7638365) == "7,638,365"
    assert fmt_ratio(0.9666) == "0.967"

def test_merge_keeps_stage_namespaces_without_collision(tmp_path):
    import json
    (tmp_path / "stage0_metrics_full.json").write_text(json.dumps({"gt": {"links": 5}}))
    (tmp_path / "stage2_metrics_full.json").write_text(json.dumps({"recall": {"pair": 0.97}}))
    out = merge_metrics(sorted(tmp_path.glob("*.json")))
    assert out["stage0_full"]["gt"]["links"] == 5
    assert out["stage2_full"]["recall"]["pair"] == 0.97

def test_failed_gate_is_never_rendered_as_pass():
    from src.report import render_gate_row
    row = render_gate_row({"gate": "G2.2", "threshold": ">=0.97", "measured": 0.94, "status": "FAIL"})
    assert "FAIL" in row and "PASS" not in row
```

- [ ] **Step 2: Run and confirm failure**

Run: `python -m pytest src/tests/test_report.py -v`
Expected: FAIL.

- [ ] **Step 3: Implement the report assembly**

Markdown, tables only, no images, at most about 60 KB, samples at most 20 rows, counts with thousands separators, ratios to 3 decimals, every number labelled with its mode and split and also present in `phase_a_metrics.json` under the spec's key. Sections in exactly the spec's order:

1. Run header — date, git commit, machine (cores, RAM, OS), modes run, total wall time, peak memory.
2. Gate summary — every gate G0.1–G2b.3 plus G6.1 with threshold, measured value, and PASS/WARN/FAIL.
3. Hypothesis checklist — one row per H1–H10 with the measured numbers, a verdict (supported / not supported / inconclusive), and the section holding the detail.
4. Data profile.
5. Normalization — the G1.3 AUC table, exact-equality rates, affix lists (top 20 per country, full list for test-only countries), tier distributions, the H5 table, postcode and house-number tables, name commonness.
6. Candidate search — recall curve, entity-level recall, breakdowns, unique contribution, missed-pair analysis, reduction ratio, singleton preview, owner check, dense addresses, tie mass, test drift, runtime per retriever.
7. Baseline — all score/rule combinations, D2-over-D1 and D3-over-D2 gains, per-country F0.5, test prediction statistics, leaderboard score if uploaded.
8. Surprises and anomalies — including the RAM shortfall against the spec's 32 GB assumption, any contract change forced by disk limits, and any gate that passed suspiciously easily.
9. Open questions for a human — at minimum: which country labels to merge (H9) (the spec forbids auto-merging "fr" with "france"), and whether `val` recall is trustworthy if it is at or near 1.000.
10. Suggestions for Phase B — at most 10 bullets, clearly marked as suggestions.
11. Appendix samples — 20 rows each, as listed in spec section 11.

- [ ] **Step 4: Run the tests, then assemble**

```bash
python -m pytest src/tests/test_report.py -v
python -m src.run --report
du -h reports/PHASE_A_REPORT.md
```

Expected: 3 passed; the report exists and is under about 60 KB.

- [ ] **Step 5: Run the done-criteria checks**

```bash
# No network libraries anywhere in src/
grep -rnE '\b(requests|urllib|httpx|http\.client|socket|aiohttp)\b' src/ && echo "NETWORK FOUND — fix" || echo "clean"
python -m pytest src/tests/ -q
python utils/validate_submission.py -m output/matching_results.tsv -c output/candidate_pairs.tsv -t dataset/test
```

Expected: `clean`; all tests pass; validator PASS.

- [ ] **Step 6: Verify a fresh clone reproduces the outputs**

```bash
cd /tmp && rm -rf repro && git clone <origin-url> repro && cd repro
ln -sfn /home/vashu/workspace/hackathone/amazon-ml/student_resource/dataset dataset
uv venv --python 3.11 && uv pip install -r requirements.txt
# then the README command sequence
```

Expected: the README commands alone regenerate both output files. Fix the README if any step is missing.

- [ ] **Step 7: Final commit and push**

```bash
git add src/report.py src/tests/test_report.py reports/PHASE_A_REPORT.md reports/phase_a_metrics.json README.md
git commit -m "docs: assemble Phase A report and merged metrics"
git push
git tag phase-a-complete && git push --tags
```

- [ ] **Step 8: Stop**

Phase A ends here. Do not start Stage 3 or Stage 4. Report the gate summary and hand over `reports/PHASE_A_REPORT.md`.

---

## Done Criteria (spec section 12)

- [ ] All gates in spec sections 6–10 PASS, or WARN with the reason written in the report
- [ ] `pytest` passes (metric, normalization and output-format tests)
- [ ] Stages 0–2b have run in full mode on train (`val` evaluated) and on test
- [ ] `output/candidate_pairs.tsv` and `output/matching_results.tsv` pass the official validator
- [ ] A fresh clone plus a clean virtual environment plus the README commands reproduces both output files
- [ ] A search of `src/` finds no network libraries or calls
- [ ] `reports/PHASE_A_REPORT.md` and `reports/phase_a_metrics.json` are complete per spec section 11
