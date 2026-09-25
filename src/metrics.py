"""F0.5 per S1 entity, macro-averaged over entities. Precision counts twice as much
as recall, so a false positive costs more than a miss.

This module is pure stdlib on purpose: it is the one place the competition metric is
defined, and gate G6.1 forbids any stage reporting an F0.5 number until its tests pass.

Because every threshold in Stage 2b is chosen by the number this file returns, it
refuses ambiguous input rather than scoring it. A silently wrong score reads as "the
baseline is bad" and sends the tuning in the wrong direction; an exception does not.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

BETA_SQ = 0.25  # beta = 0.5


def _id_set(value: Iterable[str] | None, field: str) -> set[str]:
    """Materialise a collection of entity IDs.

    Rejects `str`/`bytes` outright. `matched_entity_ids` is a comma-joined string in
    both train_ground_truth.tsv and matching_results.tsv, and `set("S2-1,S3-2")` is a
    set of *characters* that scores a plausible-looking near-zero instead of raising.
    One forgotten `.split(",")` would otherwise be invisible.

    Falsy IDs are discarded: `"".split(",") == [""]` is what reading a singleton row
    gives you, and `[""]` is truthy, so without this a singleton scores 0.0 instead of
    1.0 and every threshold sweep is pulled toward predicting more.
    """
    if isinstance(value, (str, bytes)):
        raise TypeError(
            f"{field} must be a collection of entity IDs, not a "
            f"{type(value).__name__}; split the comma-joined field first"
        )
    if value is None:
        return set()
    return {x for x in value if x}


def _f05_sets(pred_set: set[str], truth_set: set[str]) -> float:
    if not truth_set:
        return 1.0 if not pred_set else 0.0
    if not pred_set:
        return 0.0
    tp = len(pred_set & truth_set)
    if tp == 0:
        return 0.0
    precision = tp / len(pred_set)
    recall = tp / len(truth_set)
    return (1.0 + BETA_SQ) * precision * recall / (BETA_SQ * precision + recall)


def f05(pred: Iterable[str] | None, truth: Iterable[str] | None) -> float:
    """F0.5 for one S1 entity.

    Spec edge cases, implemented exactly:
      - truth empty and prediction empty -> 1.0
      - truth empty and anything predicted -> 0.0
      - truth non-empty and prediction empty -> 0.0
    """
    return _f05_sets(_id_set(pred, "pred"), _id_set(truth, "truth"))


def macro_f05(pred: Mapping[str, Iterable[str]], truth: Mapping[str, Iterable[str]]) -> float:
    """Averaged over every S1 in `truth`, singletons included. An S1 missing from
    `pred` counts as an empty prediction, never as a skipped entity.

    An empty `truth` raises: it means the caller's join produced nothing, and returning
    0.0 would be indistinguishable from a genuinely worthless prediction.
    """
    if not truth:
        raise ValueError(
            "macro_f05 got an empty truth mapping; nothing to score. This usually means "
            "a join or a split filter matched no rows."
        )
    total = 0.0
    for s1, t in truth.items():
        total += f05(pred.get(s1), t)
    return total / len(truth)


def f05_breakdown(
    pred: Mapping[str, Iterable[str]],
    truth: Mapping[str, Iterable[str]],
    singletons: Iterable[str],
) -> dict:
    """Overall macro F0.5 plus the diagnostic splits the spec requires.

    Every prediction is materialised once, up front: the values may be single-use
    iterables, and reading them twice would report a perfect prediction as 0.0
    alongside a pair precision of 1.0.
    """
    if not truth:
        raise ValueError("f05_breakdown got an empty truth mapping; nothing to score.")

    singleton_set = set(singletons)
    unknown = singleton_set - truth.keys()
    if unknown:
        # The likeliest cause is building `truth` from the exploded gt_links.parquet
        # instead of gt_entities.parquet, which drops every singleton from the
        # denominator and inflates the macro score. Fail loudly instead.
        raise ValueError(
            f"{len(unknown)} singleton(s) are absent from truth, e.g. "
            f"{sorted(unknown)[:5]}; truth must cover every S1 entity, singletons included"
        )

    pred_sets = {s: _id_set(pred.get(s), "pred") for s in truth}
    truth_sets = {s: _id_set(t, "truth") for s, t in truth.items()}

    scores = {s: _f05_sets(pred_sets[s], truth_sets[s]) for s in truth}
    sing = [s for s in truth if s in singleton_set]
    non_sing = [s for s in truth if s not in singleton_set]

    tp = n_pred = n_true = 0
    for s in truth:
        tp += len(pred_sets[s] & truth_sets[s])
        n_pred += len(pred_sets[s])
        n_true += len(truth_sets[s])

    def mean(keys: list[str]) -> float | None:
        return sum(scores[k] for k in keys) / len(keys) if keys else None

    return {
        "macro_f05": mean(list(truth)),
        "macro_f05_singletons": mean(sing),
        "macro_f05_non_singletons": mean(non_sing),
        "pair_precision": tp / n_pred if n_pred else 0.0,
        "pair_recall": tp / n_true if n_true else 0.0,
        "non_singleton_empty_pred_share": (
            sum(1 for s in non_sing if not pred_sets[s]) / len(non_sing) if non_sing else 0.0
        ),
        "singleton_non_empty_pred_share": (
            sum(1 for s in sing if pred_sets[s]) / len(sing) if sing else 0.0
        ),
        "n_entities": len(truth),
        "n_singletons": len(sing),
        "n_non_singletons": len(non_sing),
        # Predictions for S1 IDs that are not in truth are ignored by the macro score.
        # Surfaced rather than absorbed: a nonzero value is a structural bug upstream.
        "n_pred_entities_not_in_truth": len(set(pred) - truth.keys()),
    }
