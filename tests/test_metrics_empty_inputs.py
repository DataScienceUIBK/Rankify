"""Regression tests for empty datasets and empty references in generation metrics."""

from types import SimpleNamespace

import pytest

from rankify.metrics.base_metrics import (
    BLEUScore as BaseBLEUScore,
    ContainsMatch as BaseContainsMatch,
    ExactMatch as BaseExactMatch,
    F1Score as BaseF1Score,
    PrecisionScore as BasePrecisionScore,
    RecallScore as BaseRecallScore,
)
from rankify.metrics.metrics import (
    BLEUScore,
    ContainsMatch,
    ExactMatch,
    F1Score,
    PrecisionScore,
    RecallScore,
)


def _data(predictions, answers_list):
    docs = [SimpleNamespace(answers=SimpleNamespace(answers=ans)) for ans in answers_list]
    return SimpleNamespace(documents=docs, predictions=predictions)


@pytest.mark.parametrize(
    "metric_cls, key",
    [
        (ExactMatch, "exact_match"),
        (BaseExactMatch, "exact_match"),
        (F1Score, "f1_score"),
        (BaseF1Score, "f1_score"),
        (PrecisionScore, "precision"),
        (BasePrecisionScore, "precision"),
        (RecallScore, "recall"),
        (BaseRecallScore, "recall"),
        (ContainsMatch, "contains_match"),
        (BaseContainsMatch, "contains_match"),
        (BLEUScore, "bleu_score"),
        (BaseBLEUScore, "bleu_score"),
    ],
)
def test_empty_dataset_returns_zero(metric_cls, key):
    scores, per_item = metric_cls({}).calculate_metric(_data([], []))
    assert scores[key] == 0.0
    assert per_item == []


@pytest.mark.parametrize("metric_cls", [BLEUScore, BaseBLEUScore])
def test_bleu_empty_references_does_not_raise(metric_cls):
    scores, per_item = metric_cls({}).calculate_metric(_data(["paris"], [[]]))
    assert scores["bleu_score"] == 0.0
    assert per_item == [0.0]


@pytest.mark.parametrize("metric_cls", [ContainsMatch, BaseContainsMatch])
def test_contains_match_empty_normalized_answer_does_not_match_nonempty_prediction(metric_cls):
    scores, per_item = metric_cls({}).calculate_metric(_data(["paris"], [["", "the"]]))
    assert scores["contains_match"] == 0.0
    assert per_item == [0.0]

    scores_empty, per_item_empty = metric_cls({}).calculate_metric(_data([""], [[""]]))
    assert scores_empty["contains_match"] == 100.0
    assert per_item_empty == [1.0]


@pytest.mark.parametrize(
    "metric_cls",
    [ExactMatch, BaseExactMatch, F1Score, BaseF1Score, PrecisionScore, BasePrecisionScore,
     RecallScore, BaseRecallScore, ContainsMatch, BaseContainsMatch, BLEUScore, BaseBLEUScore],
)
@pytest.mark.parametrize("predictions", [[], ["paris"], ["paris", "berlin", "rome"]])
def test_prediction_count_must_match_documents(metric_cls, predictions):
    with pytest.raises(ValueError, match=rf"Got {len(predictions)} predictions for 2 documents"):
        metric_cls({}).calculate_metric(_data(predictions, [["paris"], ["berlin"]]))


@pytest.mark.parametrize("metric_cls", [ContainsMatch, BaseContainsMatch])
@pytest.mark.parametrize(
    "prediction, answer, expected",
    [
        ("No, it did not", "no", 1.0),
        ("unknown", "no", 0.0),
        ("born in 1987", "19", 0.0),
        ("Manning's last season", "Manning", 1.0),
        ("an 11-year run", "11", 1.0),
        ("the Adriatic\u2014fell", "Adriatic", 1.0),
        ("made in the US", "U.S.", 1.0),
        ("I do not know", "A.I.", 0.0),
        ("他住在北京市", "北京", 1.0),
    ],
)
def test_contains_match_uses_whole_words(metric_cls, prediction, answer, expected):
    assert metric_cls({}).calculate_contains(prediction, [answer]) == expected
