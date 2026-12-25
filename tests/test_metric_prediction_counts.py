"""A partial batch must not produce scores for just the paired prefix."""

import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from rankify.metrics.retriever_metrics import RetrieverMetrics


@pytest.fixture
def documents():
    return [
        SimpleNamespace(question=q, answers=SimpleNamespace(answers=[a]))
        for q, a in [("Capital of France?", "Paris"), ("Capital of Germany?", "Berlin")]
    ]


@pytest.mark.parametrize("predictions", [[], ["Paris"], ["Paris", "Berlin", "Rome"]])
def test_ragas_retriever_rejects_mismatched_inputs(documents, predictions):
    judge = Mock()
    with pytest.raises(ValueError, match=f"Got {len(predictions)} predictions for 2 documents"):
        RetrieverMetrics(documents).ragas_retriever(predictions, judge)
    judge.build.assert_not_called()


@pytest.mark.parametrize("predictions", [[], ["Paris"], ["Paris", "Berlin", "Rome"]])
@pytest.mark.parametrize("method", ["rouge_l", "bertscore", "ragas_generator", "dataset"])
def test_generation_rejects_mismatched_inputs(documents, predictions, method, monkeypatch):
    pytest.importorskip("ragas")
    from rankify.metrics.generator_metrics import GeneratorMetrics
    from rankify.metrics.ragas_bridge import build_ragas_dataset

    # A missing scorer must not turn invalid input into a zero score.
    monkeypatch.setitem(sys.modules, "bert_score", None)
    monkeypatch.setitem(sys.modules, "rouge_score", None)
    judge = Mock()
    metrics = GeneratorMetrics(documents)
    with pytest.raises(ValueError, match=f"Got {len(predictions)} predictions for 2 documents"):
        if method == "dataset":
            build_ragas_dataset(documents, predictions)
        elif method == "ragas_generator":
            metrics.ragas_generator(predictions, judge)
        else:
            getattr(metrics, method)(predictions)
    judge.build.assert_not_called()


def test_ragas_dataset_keeps_matching_pairs_in_order(documents):
    pytest.importorskip("ragas")
    from rankify.metrics.ragas_bridge import build_ragas_dataset

    dataset = build_ragas_dataset(iter(documents), iter(["Paris", "Berlin"]))
    assert [(s.user_input, s.response) for s in dataset.samples] == [
        ("Capital of France?", "Paris"),
        ("Capital of Germany?", "Berlin"),
    ]
