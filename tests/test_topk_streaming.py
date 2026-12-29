from types import SimpleNamespace

import pytest

from rankify.metrics.metrics import Metrics
from rankify.metrics.retriever_metrics import RetrieverMetrics


@pytest.mark.parametrize(
    "metric, method",
    [(Metrics, "calculate_retrieval_metrics"), (RetrieverMetrics, "topk_many")],
)
@pytest.mark.parametrize("reranked", [False, True])
def test_multiple_cutoffs_read_documents_once(metric, method, reranked):
    hit = SimpleNamespace(has_answer=True)
    miss = SimpleNamespace(has_answer=False)
    documents = [
        SimpleNamespace(contexts=[miss, hit], reorder_contexts=[hit, miss]),
        SimpleNamespace(contexts=[miss, miss, hit], reorder_contexts=[]),
        SimpleNamespace(contexts=[], reorder_contexts=[]),
        SimpleNamespace(contexts=[miss], reorder_contexts=None),
    ]
    evaluate = getattr(metric(iter(documents)), method)
    result = evaluate(iter([1, 3, 2, 3, 0]), use_reordered=reranked)

    assert list(result) == ["top_1", "top_3", "top_2", "top_0"]
    assert result == {
        "top_1": 25.0 if reranked else 0.0,
        "top_3": 50.0,
        "top_2": 25.0,
        "top_0": 0.0,
    }


def test_empty_cutoffs_do_not_consume_documents():
    documents = iter([SimpleNamespace(contexts=[])])
    assert RetrieverMetrics(documents).topk_many([]) == {}
    assert next(documents).contexts == []


def test_empty_documents_keep_all_cutoffs():
    assert RetrieverMetrics(iter(())).topk_many([1, 10]) == {
        "top_1": 0.0,
        "top_10": 0.0,
    }


def test_negative_slice_ends_use_each_context_length():
    hit = SimpleNamespace(has_answer=True)
    miss = SimpleNamespace(has_answer=False)
    documents = [SimpleNamespace(contexts=[hit]), SimpleNamespace(contexts=[hit, miss])]
    assert RetrieverMetrics(documents).topk_many([-1, 1]) == {
        "top_-1": 50.0,
        "top_1": 100.0,
    }
