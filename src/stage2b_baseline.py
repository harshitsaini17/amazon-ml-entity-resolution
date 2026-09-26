"""Stage 2b: score candidate pairs, decide which to keep, write the submission.

Two scores and three decision rules, tuned on `val` where labels exist and applied
unchanged to test:

  S_A  `cos_comb` straight from candidates.parquet -- free, already computed.
  S_B  mean of rapidfuzz token_set_ratio on name_core and address_norm, /100,
       falling back to the name score alone when either address is empty. An empty
       address would otherwise score 0 similarity and halve a correct pair's score.

  D1(t)          keep every candidate scoring >= t.
  D2(t1,t2,a)    keep the top candidate if it clears t1, plus extras clearing both an
                 absolute bar t2 and a relative bar a*top. One entity usually has one
                 or a few true matches, so "near the best" beats a global threshold.
  D3(t1,t2,a)    D2 after assigning each candidate record to its single best-scoring
                 S1. Legitimate only when no record is owned by two entities, which
                 Stage 0 checks (`flags.one_owner_unsafe`); skipped when it is unsafe.

F0.5 weights precision double, so a rule that emits a marginal extra is punished
harder than one that emits nothing. That asymmetry is why D2/D3 exist at all.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl
from rapidfuzz import fuzz, process

from src.io_utils import step, write_json
from src.metrics import f05_breakdown, macro_f05

SUBMISSION_HEADER = ("source1_entity_id", "matched_entity_ids")
CANDIDATE_HEADER = ("source1_entity_id", "candidate_entity_ids")
SCORES = ("S_A", "S_B")


# --------------------------------------------------------------------------- scores

def _ratio(left: list[str], right: list[str]) -> np.ndarray:
    """Elementwise token_set_ratio, 0-100. `cpdist` pairs row i with row i in C++
    across every core; a Python loop over millions of pairs would dominate the stage."""
    if not left:
        return np.zeros(0, dtype=np.float32)
    return np.asarray(process.cpdist(left, right, scorer=fuzz.token_set_ratio,
                                     workers=-1), dtype=np.float32)


def score_pairs(pairs: pl.DataFrame, which: str) -> pl.DataFrame:
    """Add a `score` column. `which` is "S_A" (cosine) or "S_B" (fuzzy strings)."""
    if which == "S_A":
        return pairs.with_columns(pl.col("cos_comb").cast(pl.Float64).alias("score"))
    if which != "S_B":
        raise ValueError(f"unknown score {which!r}; expected one of {SCORES}")

    name = _ratio(pairs.get_column("name_core_s1").to_list(),
                  pairs.get_column("name_core_cand").to_list())
    addr = _ratio(pairs.get_column("address_norm_s1").to_list(),
                  pairs.get_column("address_norm_cand").to_list())
    # Either side empty -> the address comparison carries no information, so drop it
    # rather than averaging a structural zero into a good name match.
    empty = (pairs.get_column("address_norm_s1").str.len_chars() == 0).to_numpy() | \
            (pairs.get_column("address_norm_cand").str.len_chars() == 0).to_numpy()
    score = np.where(empty, name, (name + addr) / 2.0) / 100.0
    return pairs.with_columns(pl.Series("score", score, dtype=pl.Float64))


# ------------------------------------------------------------------- decision rules

def _grouped(scored: pl.DataFrame) -> pl.DataFrame:
    """One row per s1_id: candidate ids and scores, sorted by score desc then id.

    cand_id breaks score ties so a re-run cannot reorder the kept set.
    """
    return (scored.sort(["s1_id", "score", "cand_id"], descending=[False, True, False])
            .group_by("s1_id", maintain_order=True)
            .agg(pl.col("cand_id"), pl.col("score")))


def _emit(kept: dict[str, set[str]], all_s1: list[str] | None) -> dict[str, set[str]]:
    """Every entity in `all_s1` gets a key, even one whose candidates were all rejected:
    the submission needs a row for it, and a missing key would silently drop that row."""
    if all_s1 is None:
        return kept
    return {s: kept.get(s, set()) for s in all_s1}


def apply_d1(scored: pl.DataFrame, t: float,
             all_s1: list[str] | None = None) -> dict[str, set[str]]:
    keep = scored.filter(pl.col("score") >= t)
    out: dict[str, set[str]] = {}
    if keep.height:
        g = keep.group_by("s1_id").agg(pl.col("cand_id"))
        for s1, cands in zip(g.get_column("s1_id").to_list(),
                             g.get_column("cand_id").to_list()):
            out[s1] = set(cands)
    # An entity whose every candidate fell below t still answers "no match".
    for s1 in scored.get_column("s1_id").unique().to_list():
        out.setdefault(s1, set())
    return _emit(out, all_s1)


def _d2_from_grouped(grouped: pl.DataFrame, t1: float, t2: float,
                     a: float) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s1, cands, scores in grouped.iter_rows():
        top = scores[0]
        if top < t1:
            out[s1] = set()
            continue
        bar = max(t2, a * top)
        # scores is sorted desc, so the kept prefix ends at the first score below `bar`.
        keep = {cands[0]}
        for cid, sc in zip(cands[1:], scores[1:]):
            if sc < bar:
                break
            keep.add(cid)
        out[s1] = keep
    return out


def apply_d2(scored: pl.DataFrame, t1: float, t2: float, a: float,
             all_s1: list[str] | None = None) -> dict[str, set[str]]:
    return _emit(_d2_from_grouped(_grouped(scored), t1, t2, a), all_s1)


def apply_d3(scored: pl.DataFrame, t1: float, t2: float, a: float,
             all_s1: list[str] | None = None) -> dict[str, set[str]]:
    """D2 after one-owner assignment: each cand_id survives only for its best S1."""
    best = (scored.sort(["cand_id", "score", "s1_id"], descending=[False, True, False])
            .unique(subset="cand_id", keep="first", maintain_order=True))
    kept = _d2_from_grouped(_grouped(best), t1, t2, a)
    # An S1 that lost every candidate to a rival still needs a key.
    for s1 in scored.get_column("s1_id").unique().to_list():
        kept.setdefault(s1, set())
    return _emit(kept, all_s1)


# -------------------------------------------------------------------------- tuning

class _Flat:
    """Val candidates as flat numpy arrays, sorted by score desc within each entity.

    The grid is ~1,100 combinations per rule. Re-deciding from the candidate frame for
    each would take hours; one pass over a flat array is milliseconds, because on a
    descending run "keep scores >= bar" is a prefix, so both the kept count and the
    true-positive count are segment sums of a boolean.

    `all_s1` is every entity Stage 2 searched, not just those that retrieved something.
    An entity with no candidates cannot be dropped from the mean: it predicts nothing,
    which scores 0 when it has a true match and 1.0 when it is a genuine singleton.
    Dropping it would inflate every number here and invalidate the comparison against
    the all-empty baseline that G2b.3 turns on.
    """

    def __init__(self, scored: pl.DataFrame, truth: dict[str, set[str]],
                 all_s1: list[str]):
        s = scored.sort(["s1_id", "score", "cand_id"], descending=[False, True, False])
        s1_list = s.get_column("s1_id").to_list()
        cand = s.get_column("cand_id").to_list()
        self.score = s.get_column("score").to_numpy().astype(np.float64)
        self.is_true = np.fromiter((c in truth.get(q, ()) for q, c in zip(s1_list, cand)),
                                   dtype=bool, count=len(cand))
        if s1_list:
            arr = np.asarray(s1_list)
            first = np.flatnonzero(np.r_[True, arr[1:] != arr[:-1]])
        else:
            first = np.zeros(0, dtype=np.int64)
        self.start = np.r_[first, len(s1_list)].astype(np.int64)
        self.ids = [s1_list[i] for i in first]
        self.n = len(self.ids)
        self.top = self.score[first] if self.n else np.zeros(0)
        self.n_truth = np.array([len(truth.get(q, ())) for q in self.ids],
                                dtype=np.float64)
        self.rows = (np.repeat(np.arange(self.n), np.diff(self.start)) if self.n
                     else np.zeros(0, dtype=np.int64))
        present = set(self.ids)
        self.n_all = len(all_s1)
        # Entities with no candidate row at all, folded in as a constant: each predicts
        # nothing, so it scores 1.0 exactly when it has no true match.
        self.missing_credit = float(sum(1 for q in all_s1
                                        if q not in present and not truth.get(q)))

    def _f05(self, kept: np.ndarray, tp: np.ndarray) -> float:
        """Macro F0.5 over every searched entity, beta^2 = 0.25."""
        if not self.n_all:
            return 0.0
        with np.errstate(divide="ignore", invalid="ignore"):
            prec = np.where(kept > 0, tp / np.maximum(kept, 1), 0.0)
            rec = np.where(self.n_truth > 0, tp / np.maximum(self.n_truth, 1), 0.0)
            denom = 0.25 * prec + rec
            f = np.where(denom > 0, 1.25 * prec * rec / np.maximum(denom, 1e-12), 0.0)
        # truth empty and nothing predicted -> 1.0 (a correctly identified singleton).
        f = np.where((self.n_truth == 0) & (kept == 0), 1.0, f)
        return float(f.sum() + self.missing_credit) / self.n_all

    def _segments(self, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        cum = np.r_[0.0, np.cumsum(keep, dtype=np.float64)]
        cum_t = np.r_[0.0, np.cumsum(keep & self.is_true, dtype=np.float64)]
        kept = cum[self.start[1:]] - cum[self.start[:-1]]
        tp = cum_t[self.start[1:]] - cum_t[self.start[:-1]]
        return kept, tp

    def d1(self, t: float) -> float:
        return self._f05(*self._segments(self.score >= t))

    def d2(self, t1: float, t2: float, a: float) -> float:
        if not self.n:
            return self._f05(np.zeros(0), np.zeros(0))
        bar = np.maximum(t2, a * self.top)
        keep = self.score >= bar[self.rows]
        # The whole entity emits nothing unless its best candidate cleared t1.
        keep &= (self.top >= t1)[self.rows]
        return self._f05(*self._segments(keep))


def tune(scored: dict[str, pl.DataFrame], truth: dict[str, set[str]], cfg,
         run_d3: bool, all_s1: list[str], section=None) -> tuple[pl.DataFrame, dict]:
    """Sweep the grid for every score x rule; return the table and the overall best.

    `section` is the config block holding `grid` and `alpha_values` (default
    `cfg.stage2b`); Stage 3 passes its own, since model probabilities want a wider grid.
    """
    section = section if section is not None else cfg.stage2b
    g = section.grid
    ts = [round(g.t_min + i * g.t_step, 6)
          for i in range(int(round((g.t_max - g.t_min) / g.t_step)) + 1)]
    alphas = list(section.alpha_values)
    rows: list[dict] = []

    for which, frame in scored.items():
        flat = _Flat(frame, truth, all_s1)
        flats = {"D1": flat, "D2": flat}
        if run_d3:
            best_owner = (frame.sort(["cand_id", "score", "s1_id"],
                                     descending=[False, True, False])
                          .unique(subset="cand_id", keep="first", maintain_order=True))
            # D3 drops rows, so entities that lost every candidate must still be scored.
            flats["D3"] = _Flat(best_owner, truth, all_s1)
        for rule, flat in flats.items():
            if rule == "D1":
                for t in ts:
                    rows.append({"score": which, "rule": rule, "t1": t, "t2": None,
                                 "alpha": None, "macro_f05": flat.d1(t)})
            else:
                for t1 in ts:
                    # t2 above t1 would make an extra harder to keep than the top hit.
                    for t2 in [x for x in ts if x <= t1]:
                        for a in alphas:
                            rows.append({"score": which, "rule": rule, "t1": t1,
                                         "t2": t2, "alpha": a,
                                         "macro_f05": flat.d2(t1, t2, a)})
    table = pl.DataFrame(rows).sort("macro_f05", descending=True)
    best = table.row(0, named=True)
    return table, best


# ---------------------------------------------------------------------- submission

def write_submission(pred: dict[str, set[str]], all_s1: list[str], path: str,
                     header: tuple[str, str] = SUBMISSION_HEADER) -> None:
    """One row per query S1, sorted by id; ids comma-joined, no spaces or quotes.

    An entity with no predictions still gets a row with an empty second field: the
    scorer requires every S1 to appear, and "empty" is a valid answer meaning
    "no match", which is correct for a genuine singleton.
    """
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="\n", encoding="utf-8") as fh:
        fh.write(f"{header[0]}\t{header[1]}\n")
        for s1 in sorted(all_s1):
            fh.write(f"{s1}\t{','.join(sorted(pred.get(s1, ())))}\n")


# --------------------------------------------------------------------------- driver

def _text_index(cfg, split: str) -> pl.LazyFrame:
    return (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")
            .select("entity_id", "name_core", "address_norm"))


def _part_files(cfg, split: str) -> list[Path]:
    from src.stage2_merge import candidates_dir
    return sorted(candidates_dir(cfg, split).rglob("*.parquet"))


def _scored_part(path: Path, text: pl.DataFrame, which: str) -> pl.DataFrame:
    """One candidate part, joined to both sides' text and scored.

    Parts are processed one at a time and only (s1_id, cand_id, score) is kept. Holding
    the joined text for a whole split at once is several GB of Python strings, and S_B
    needs the strings only for the moment it scores them.
    """
    pairs = (pl.read_parquet(path, columns=["s1_id", "cand_id", "cos_comb"])
             .join(text.rename({"entity_id": "s1_id",
                                "name_core": "name_core_s1",
                                "address_norm": "address_norm_s1"}),
                   on="s1_id", how="left")
             .join(text.rename({"entity_id": "cand_id",
                                "name_core": "name_core_cand",
                                "address_norm": "address_norm_cand"}),
                   on="cand_id", how="left")
             .with_columns(pl.col("^name_core.*$|^address_norm.*$").fill_null("")))
    return score_pairs(pairs, which).select("s1_id", "cand_id", "score")


def _all_s1(cfg, split: str) -> list[str]:
    """Every S1 of the split, searched or not.

    The submission needs a row for each one: an entity Stage 2 never searched still has
    to answer, and its answer is "no match".
    """
    return (pl.scan_parquet(Path(cfg.paths.artifacts) / split / "norm.parquet")
            .filter(pl.col("source") == 1).select("entity_id").sort("entity_id")
            .collect().get_column("entity_id").to_list())


def _apply_best(scored: pl.DataFrame, best: dict) -> dict[str, set[str]]:
    if best["rule"] == "D1":
        return apply_d1(scored, best["t1"])
    fn = apply_d2 if best["rule"] == "D2" else apply_d3
    return fn(scored, best["t1"], best["t2"], best["alpha"])


def run(cfg, split: str, mode: str) -> dict:
    """train: tune the grid on val and record the winner. test: apply it and submit."""
    from src.stage2_merge import write_candidate_tsv

    metrics: dict = {"split": split, "mode": mode, "config_hash": cfg.hash}
    text = _text_index(cfg, split).collect()
    parts = _part_files(cfg, split)
    if not parts:
        raise FileNotFoundError(
            f"no candidate parts for split {split!r}; run --stage 2 then --stage 2m first")
    best_path = Path(cfg.paths.reports) / "stage2b_best.json"

    if split == "train":
        adir = Path(cfg.paths.artifacts) / "train"
        from src.stage2_search import query_ids
        searched = query_ids(cfg, "train", mode).get_column("entity_id")
        val = (pl.scan_parquet(adir / "split.parquet").filter(pl.col("split") == "val")
               .collect().get_column("entity_id"))
        ids = searched.filter(searched.is_in(val.implode()))
        # Tune only over countries that actually have candidates. A country whose
        # search never ran (a partial run) would add entities that predict nothing and
        # score 0, measuring the missing run rather than the decision rules.
        from src.stage2_merge import candidates_dir
        live = (pl.scan_parquet(candidates_dir(cfg, "train") / "**/*.parquet")
                .select(pl.col("country").unique()).collect().get_column("country"))
        country_of = (pl.scan_parquet(adir / "norm.parquet")
                      .filter(pl.col("source") == 1)
                      .filter(pl.col("entity_id").is_in(ids.implode()))
                      .select("entity_id", "country").collect())
        # Same per-country cap the search applied: capped-out entities were never
        # searched, so scoring them would measure the cap, not the rules.
        from src.stage2_search import _cap_queries
        live_rows = country_of.filter(pl.col("country").is_in(live.implode()))
        ids = pl.concat([_cap_queries(g, cfg)
                         for _, g in live_rows.group_by("country")]
                        ).get_column("entity_id").sort()
        metrics["query_cap_per_country"] = int(cfg.stage2.query_cap_per_country)
        metrics["tuned_countries"] = sorted(live.to_list())
        id_set = ids.implode()

        gt = (pl.scan_parquet(adir / "gt_links.parquet")
              .filter(pl.col("s1_id").is_in(id_set)).collect())
        truth: dict[str, set[str]] = {}
        for a, b in zip(gt.get_column("s1_id").to_list(),
                        gt.get_column("match_id").to_list()):
            truth.setdefault(a, set()).add(b)
        all_s1 = ids.to_list()
        metrics["n_tuning_entities"] = len(all_s1)
        metrics["n_truth_links"] = int(gt.height)
        # The score to beat: predict nothing for everyone. It is exactly the singleton
        # share, and G2b.3 asks whether the pipeline beats it by a clear margin.
        metrics["all_empty_baseline"] = (
            sum(1 for q in all_s1 if not truth.get(q)) / len(all_s1) if all_s1 else 0.0)

        scored: dict[str, pl.DataFrame] = {}
        for which in SCORES:
            with step(f"stage2b score {which} split=train"):
                frames = [_scored_part(p, text, which) for p in parts]
                df = pl.concat(frames)
                scored[which] = df.filter(pl.col("s1_id").is_in(id_set))

        run_d3 = not bool(cfg.stage2.get("one_owner_unsafe", False))
        with step("stage2b tune"):
            table, best = tune(scored, truth, cfg, run_d3, all_s1)
        metrics["best"] = best
        metrics["d3_ran"] = run_d3
        metrics["grid_rows"] = table.height

        lines = ["# Stage 2b tuning (train val)", "",
                 f"Tuned over {len(all_s1):,} searched val entities carrying "
                 f"{gt.height:,} true links.",
                 f"All-empty baseline (the singleton share): "
                 f"**{metrics['all_empty_baseline']:.4f}**", "",
                 "Best per score x rule:", "",
                 "| score | rule | t1 | t2 | alpha | macro F0.5 |",
                 "| --- | --- | --- | --- | --- | --- |"]
        for row in (table.sort("macro_f05", descending=True)
                    .unique(subset=["score", "rule"], keep="first", maintain_order=True)
                    .iter_rows(named=True)):
            t2 = "-" if row["t2"] is None else f"{row['t2']:.3f}"
            al = "-" if row["alpha"] is None else f"{row['alpha']:.2f}"
            lines.append(f"| {row['score']} | {row['rule']} | {row['t1']:.3f} | {t2} "
                         f"| {al} | {row['macro_f05']:.4f} |")
        lines += ["", f"Overall best: **{best['score']} / {best['rule']}** at "
                      f"macro F0.5 **{best['macro_f05']:.4f}**."]
        Path(cfg.paths.reports).mkdir(parents=True, exist_ok=True)
        (Path(cfg.paths.reports) / "stage2b_tuning.md").write_text("\n".join(lines) + "\n")
        write_json(best, best_path)

        pred = _apply_best(scored[best["score"]], best)
        singles = [q for q in all_s1 if not truth.get(q)]
        metrics["breakdown"] = f05_breakdown(
            {q: pred.get(q, set()) for q in all_s1},
            {q: truth.get(q, set()) for q in all_s1}, singles)
        metrics["macro_f05_recomputed"] = macro_f05(
            {q: pred.get(q, set()) for q in all_s1},
            {q: truth.get(q, set()) for q in all_s1})
        return metrics

    # --- test: apply the winner chosen on train, unchanged (H7)
    if not best_path.exists():
        raise FileNotFoundError(
            f"{best_path} missing; run --stage 2b --split train first so the rule "
            "applied to test is the one tuned on labels")
    best = json.loads(best_path.read_text())
    metrics["best"] = best
    pred: dict[str, set[str]] = {}
    with step(f"stage2b apply {best['score']}/{best['rule']} split=test"):
        for p in parts:
            # Part files hold disjoint, complete s1_id blocks, so a rule that needs every
            # candidate of an entity still sees them all.
            pred.update(_apply_best(_scored_part(p, text, best["score"]), best))
    all_s1 = _all_s1(cfg, "test")
    out = Path(cfg.paths.output) / "matching_results.tsv"
    write_submission(pred, all_s1, str(out))
    metrics["submission"] = {"path": str(out), "rows": len(all_s1)}
    metrics["n_predicted_non_empty"] = sum(1 for s in all_s1 if pred.get(s))
    metrics["candidate_tsv"] = write_candidate_tsv(cfg, "test")
    return metrics
