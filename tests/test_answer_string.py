"""Regression tests for an Answer created from a single string."""

import json

import pytest

from rankify.dataset.dataset import Answer, Dataset
from rankify.metrics.metrics import Metrics


def test_string_answer_is_kept():
    assert Answer("Paris").answers == ["Paris"]


@pytest.mark.parametrize("blank", ["", "  ", None, []])
def test_blank_answer_stays_empty(blank):
    # The RAG methods and examples use Answer("") for "no reference answer"
    assert Answer(blank).answers == []


@pytest.mark.parametrize(
    "answers, expected",
    [(1879, ["1879"]), (["Paris", "Lyon"], ["Paris", "Lyon"]), ([1879], ["1879"])],
)
def test_other_answer_types_are_unchanged(answers, expected):
    assert Answer(answers).answers == expected


@pytest.mark.parametrize("answers", ["Paris", ["Paris"]])
def test_correct_prediction_scores_100_after_loading(tmp_path, answers):
    path = tmp_path / "data.json"
    entry = {"question": "What is the capital of France?", "answers": answers, "ctxs": []}
    path.write_text(json.dumps([entry]), encoding="utf-8")

    docs = Dataset.load_dataset(str(path))
    scores = Metrics(docs).calculate_generation_metrics(["Paris"])

    assert scores == {
        "exact_match": 100.0,
        "f1_score": 100.0,
        "precision": 100.0,
        "recall": 100.0,
        "contains_match": 100.0,
    }


def test_missing_answers_field_still_scores_0(tmp_path):
    path = tmp_path / "data.json"
    path.write_text(json.dumps([{"question": "q", "ctxs": []}]), encoding="utf-8")

    docs = Dataset.load_dataset(str(path))

    assert docs[0].answers.answers == []
    assert Metrics(docs).calculate_generation_metrics([""])["exact_match"] == 0.0
