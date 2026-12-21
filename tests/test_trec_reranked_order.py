"""Check the score ordering used by trec_eval for reranked runs."""

from types import SimpleNamespace

import pytest

from rankify.metrics.base_metrics import Metrics as BaseMetrics
from rankify.metrics.metrics import Metrics
from rankify.metrics.retriever_metrics import RetrieverMetrics


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
def test_trec_scores_follow_reranked_order(evaluator):
    # Listwise rerankers such as FIRST reuse contexts with their retrieval scores.
    original = [SimpleNamespace(id="B", score=9.5), SimpleNamespace(id="A", score=3.5)]
    doc = SimpleNamespace(id=1, contexts=original, reorder_contexts=original[::-1])
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    rows = [line.split() for line in export(use_reordered=True).splitlines()]
    assert [row[2] for row in rows] == ["A", "B"]
    assert float(rows[0][4]) > float(rows[1][4])
    assert export() == "1 Q0 B 1 9.5 bm25\n1 Q0 A 2 3.5 bm25"
