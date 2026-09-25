import pytest

from src.metrics import f05, f05_breakdown, macro_f05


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


def test_disjoint_prediction_is_zero():
    assert f05({"S2-9"}, {"S2-1"}) == 0.0


def test_precision_weighs_double():
    """One extra false positive must cost MORE than one miss.

    truth = {S2-1, S2-2}. Adding a wrong third id gives P=2/3, R=1 -> 0.714.
    Dropping to one correct id gives P=1, R=1/2 -> 0.833. So the false positive
    costs 0.286 and the miss only 0.167: the lower score is the worse outcome.
    """
    extra_fp = f05({"S2-1", "S2-2", "S2-3"}, {"S2-1", "S2-2"})
    one_miss = f05({"S2-1"}, {"S2-1", "S2-2"})
    assert extra_fp < one_miss
    assert round(extra_fp, 3) == 0.714 and round(one_miss, 3) == 0.833


def test_none_is_treated_as_empty():
    assert f05(None, None) == 1.0
    assert f05(None, {"S2-1"}) == 0.0


def test_duplicates_in_prediction_do_not_inflate_precision():
    assert f05(["S2-1", "S2-1"], {"S2-1"}) == 1.0


def test_macro_counts_missing_pred_entity_as_empty():
    truth = {"S1-a": {"S2-1"}, "S1-b": set()}
    # S1-a absent from pred -> 0.0 ; S1-b empty truth and empty pred -> 1.0
    assert macro_f05({}, truth) == 0.5


def test_macro_over_empty_truth_raises_instead_of_scoring_zero():
    """An empty truth mapping means the caller's join produced nothing. Returning 0.0
    would be indistinguishable from a maximally bad prediction, and since Stage 2b takes
    an argmax over a threshold grid, an all-zero grid would pick an arbitrary threshold."""
    with pytest.raises(ValueError, match="empty truth"):
        macro_f05({"S1-a": {"S2-1"}}, {})


def test_macro_ignores_predictions_for_unknown_entities():
    truth = {"S1-a": {"S2-1"}}
    assert macro_f05({"S1-a": {"S2-1"}, "S1-zzz": {"S2-9"}}, truth) == 1.0


def test_breakdown_reports_all_required_keys():
    truth = {"S1-a": {"S2-1", "S3-2"}, "S1-b": set(), "S1-c": {"S2-9"}}
    pred = {"S1-a": {"S2-1"}, "S1-b": {"S2-5"}, "S1-c": set()}
    out = f05_breakdown(pred, truth, singletons={"S1-b"})
    for key in (
        "macro_f05", "macro_f05_singletons", "macro_f05_non_singletons",
        "pair_precision", "pair_recall", "non_singleton_empty_pred_share",
        "singleton_non_empty_pred_share",
    ):
        assert key in out
    assert out["pair_precision"] == pytest.approx(1 / 2)  # 1 TP of 2 predicted
    assert out["pair_recall"] == pytest.approx(1 / 3)     # 1 TP of 3 true
    assert out["singleton_non_empty_pred_share"] == 1.0
    assert out["non_singleton_empty_pred_share"] == pytest.approx(0.5)


def test_all_empty_baseline_scores_the_singleton_share():
    # G2b.3's reference point: predicting nothing scores exactly the singleton share.
    truth = {f"S1-{i}": ({"S2-1"} if i else set()) for i in range(20)}
    assert macro_f05({}, truth) == pytest.approx(1 / 20)


def test_comma_joined_string_is_rejected_not_scored_per_character():
    """matched_entity_ids is comma-joined in both the ground truth and the submission.
    set("S2-1,S3-2") is a set of characters, which scores a plausible near-zero instead
    of failing, so one forgotten split() would be invisible."""
    with pytest.raises(TypeError, match="split the comma-joined field"):
        f05("S2-1", {"S2-1"})
    with pytest.raises(TypeError):
        f05({"S2-1"}, "S2-1,S3-2")


def test_empty_string_id_from_splitting_a_singleton_row_scores_one():
    """"".split(",") == [""], which is truthy, so without discarding falsy ids a
    singleton would score 0.0 instead of 1.0 and every threshold sweep would be pulled
    toward predicting more."""
    assert f05([""], set()) == 1.0
    assert f05([""], [""]) == 1.0


def test_breakdown_accepts_single_use_iterables():
    """The values may be generators. Consuming them twice reported a perfect prediction
    as macro 0.0 while pair_precision said 1.0."""
    pred = {"S1-a": (x for x in ["S2-1"]), "S1-b": (x for x in ["S2-2"])}
    truth = {"S1-a": {"S2-1"}, "S1-b": {"S2-2"}}
    out = f05_breakdown(pred, truth, [])
    assert out["macro_f05"] == 1.0
    assert out["pair_precision"] == 1.0
    assert out["pair_recall"] == 1.0


def test_breakdown_rejects_singletons_missing_from_truth():
    """Building truth from gt_links.parquet instead of gt_entities.parquet drops every
    singleton from the denominator and inflates the macro score. Fail loudly."""
    with pytest.raises(ValueError, match="absent from truth"):
        f05_breakdown({}, {"S1-a": {"S2-1"}}, ["S1-b", "S1-c"])


def test_breakdown_counts_predictions_for_unknown_entities():
    out = f05_breakdown(
        {"S1-a": {"S2-1"}, "S1-zzz": {"S2-9"}}, {"S1-a": {"S2-1"}}, []
    )
    assert out["macro_f05"] == 1.0            # strays never change the score
    assert out["n_pred_entities_not_in_truth"] == 1   # but they are surfaced
