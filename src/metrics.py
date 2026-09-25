"""F0.5 per S1 entity, macro-averaged over entities. Precision counts twice as much
as recall, so a false positive costs more than a miss.

This module is pure stdlib on purpose: it is the one place the competition metric is
defined, and gate G6.1 forbids any stage reporting an F0.5 number until its tests pass.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

BETA_SQ = 0.25  # beta = 0.5


def f05(pred: Iterable[str] | None, truth: Iterable[str] | None) -> float:
    """F0.5 for one S1 entity.

    Spec edge cases, implemented exactly:
      - truth empty and prediction empty -> 1.0
      - truth empty and anything predicted -> 0.0
      - truth non-empty and prediction empty -> 0.0
    """
    pred_set = set(pred) if pred else set()
    truth_set = set(truth) if truth else set()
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


def macro_f05(pred: Mapping[str, Iterable[str]], truth: Mapping[str, Iterable[str]]) -> float:
    """Averaged over every S1 in `truth`, singletons included. An S1 missing from
    `pred` counts as an empty prediction, never as a skipped entity."""
    if not truth:
        return 0.0
    total = 0.0
    for s1, t in truth.items():
        total += f05(pred.get(s1), t)
    return total / len(truth)


def f05_breakdown(
    pred: Mapping[str, Iterable[str]],
    truth: Mapping[str, Iterable[str]],
    singletons: Iterable[str],
) -> dict:
    """Overall macro F0.5 plus the diagnostic splits the spec requires."""
    singleton_set = set(singletons)
    sing = {s: t for s, t in truth.items() if s in singleton_set}
    non_sing = {s: t for s, t in truth.items() if s not in singleton_set}

    tp = n_pred = n_true = 0
    for s1, t in truth.items():
        p = set(pred.get(s1) or ())
        t_set = set(t or ())
        tp += len(p & t_set)
        n_pred += len(p)
        n_true += len(t_set)

    return {
        "macro_f05": macro_f05(pred, truth),
        "macro_f05_singletons": macro_f05(pred, sing) if sing else None,
        "macro_f05_non_singletons": macro_f05(pred, non_sing) if non_sing else None,
        "pair_precision": tp / n_pred if n_pred else 0.0,
        "pair_recall": tp / n_true if n_true else 0.0,
        "non_singleton_empty_pred_share": (
            sum(1 for s in non_sing if not pred.get(s)) / len(non_sing) if non_sing else 0.0
        ),
        "singleton_non_empty_pred_share": (
            sum(1 for s in sing if pred.get(s)) / len(sing) if sing else 0.0
        ),
        "n_entities": len(truth),
        "n_singletons": len(sing),
        "n_non_singletons": len(non_sing),
    }
