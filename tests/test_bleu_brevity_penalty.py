"""Regression tests for the brevity penalty in BLEUScore."""

import math
from types import SimpleNamespace

import pytest

from rankify.metrics.base_metrics import BLEUScore as BaseBLEUScore
from rankify.metrics.metrics import BLEUScore

REFERENCE = "the eiffel tower is located in central paris france"


def _data(prediction, answers):
    doc = SimpleNamespace(answers=SimpleNamespace(answers=answers))
    return SimpleNamespace(documents=[doc], predictions=[prediction])


@pytest.mark.parametrize("metric_class", [BLEUScore, BaseBLEUScore])
def test_short_prefix_is_penalized(metric_class):
    # 4 of the 8 normalized reference tokens: every n-gram matches, so only the
    # brevity penalty exp(1 - 8/4) keeps the score below 1.0.
    score, _ = metric_class({}).calculate_metric(_data("eiffel tower is located", [REFERENCE]))
    assert score["bleu_score"] == pytest.approx(math.exp(1 - 8 / 4))


@pytest.mark.parametrize("metric_class", [BLEUScore, BaseBLEUScore])
@pytest.mark.parametrize(
    "other_reference, expected",
    [
        ("paris", math.exp(1 - 5 / 4)),  # 5 tokens is closer to 4 than 1.
        ("eiffel tower location", 1.0),  # Equidistant: prefer the shorter reference.
    ],
)
def test_closest_reference_length_for_brevity_penalty(metric_class, other_reference, expected):
    answers = ["eiffel tower is located here", other_reference]
    score, _ = metric_class({}).calculate_metric(_data("eiffel tower is located", answers))
    assert score["bleu_score"] == pytest.approx(expected)


@pytest.mark.parametrize("metric_class", [BLEUScore, BaseBLEUScore])
def test_exact_prediction_scores_one(metric_class):
    score, _ = metric_class({}).calculate_metric(_data(REFERENCE, [REFERENCE]))
    assert score["bleu_score"] == pytest.approx(1.0)


@pytest.mark.parametrize("metric_class", [BLEUScore, BaseBLEUScore])
def test_empty_prediction_scores_zero(metric_class):
    score, _ = metric_class({"bleu_smooth": True}).calculate_metric(_data("", [REFERENCE]))
    assert score["bleu_score"] == 0.0
