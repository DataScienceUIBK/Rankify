"""Regression tests for answer normalization used by EM/F1/contains metrics."""

from types import SimpleNamespace

from rankify.metrics.base_metrics import ExactMatch as BaseExactMatch
from rankify.metrics.base_metrics import normalize_answer as base_normalize_answer
from rankify.metrics.metrics import ExactMatch, F1Score, normalize_answer


def _data(prediction, answers):
    doc = SimpleNamespace(answers=SimpleNamespace(answers=answers))
    return SimpleNamespace(documents=[doc], predictions=[prediction])


def test_newline_separated_words_stay_separate():
    # A model answer with a line break between two words was collapsed into one token.
    assert normalize_answer("Paris\nFrance") == "paris france"
    assert base_normalize_answer("Paris\tFrance") == "paris france"


def test_non_ascii_answers_are_not_emptied():
    # Every non-[a-z0-9 ] character was deleted, so any two Arabic answers normalized to "".
    assert normalize_answer("القاهرة") == "القاهرة"
    assert normalize_answer("Beyoncé") == "beyoncé"
    score, _ = ExactMatch({}).calculate_metric(_data("القاهرة", ["الإسكندرية"]))
    assert score["exact_match"] == 0.0
    score, _ = BaseExactMatch({}).calculate_metric(_data("القاهرة", ["الإسكندرية"]))
    assert score["exact_match"] == 0.0


def test_punctuation_and_articles_still_removed():
    assert normalize_answer("The U.S.A.!") == "usa"
    assert normalize_answer("an apple, a day") == "apple day"
    assert normalize_answer("«القاهرة»،") == "القاهرة"


def test_f1_on_non_ascii_answers():
    score, _ = F1Score({}).calculate_metric(_data("القاهرة عاصمة", ["القاهرة"]))
    assert 0.0 < score["f1_score"] < 100.0
