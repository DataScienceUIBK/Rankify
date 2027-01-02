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


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
@pytest.mark.parametrize(
    "scores", [(None, None), (None, 9.5), (0.0, -1.5), (float("inf"), float("-inf"))]
)
def test_trec_retrieval_scores(evaluator, scores):
    contexts = [SimpleNamespace(id=key, score=value) for key, value in zip(("B", "A"), scores)]
    doc = SimpleNamespace(id=1, contexts=contexts, reorder_contexts=None)
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    rows = [line.split() for line in export().splitlines()]
    assert [row[2] for row in rows] == ["B", "A"]
    exported = [float(row[4]) for row in rows]
    if None in scores:
        assert exported[0] > exported[1]
    else:
        assert exported == list(scores)
    assert [ctx.score for ctx in contexts] == list(scores)


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
@pytest.mark.parametrize(
    "scores", [(1.0, float("nan"), 1.0), (None, "NaN", 2.0), (1.0, 2.0, float("nan"))]
)
def test_trec_rejects_nan_unless_reranked(evaluator, scores):
    contexts = [SimpleNamespace(id=key, score=value) for key, value in zip("ABC", scores)]
    doc = SimpleNamespace(id=1, contexts=contexts, reorder_contexts=contexts[::-1])
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    with pytest.raises(ValueError, match="NaN"):
        export()
    assert export(use_reordered=True).splitlines() == [
        "1 Q0 C 1 3 rankify",
        "1 Q0 B 2 2 rankify",
        "1 Q0 A 3 1 rankify",
    ]


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
@pytest.mark.parametrize("missing_id", [None, "None"])
def test_trec_rejects_missing_document_id(evaluator, missing_id):
    # Document.__init__ stringifies a missing id to "None"; a raw None reaches
    # the exporter from duck-typed documents. Either way the run would merge
    # every id-less query into one fake query keyed "None".
    contexts = [SimpleNamespace(id="p1", score=9.0)]
    question = SimpleNamespace(question="Capital of France?")
    doc = SimpleNamespace(id=missing_id, question=question, contexts=contexts, reorder_contexts=None)
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    with pytest.raises(ValueError, match="document id") as excinfo:
        export()
    # The message names the document by position and question so it is easy to find.
    assert "position 0" in str(excinfo.value)
    assert "Capital of France?" in str(excinfo.value)


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
@pytest.mark.parametrize("missing_id", [None, "None"])
def test_trec_rejects_missing_context_id(evaluator, missing_id):
    contexts = [SimpleNamespace(id=missing_id, score=9.0)]
    question = SimpleNamespace(question="Capital of France?")
    doc = SimpleNamespace(id="q1", question=question, contexts=contexts, reorder_contexts=None)
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    with pytest.raises(ValueError, match="context id") as excinfo:
        export()
    assert "Capital of France?" in str(excinfo.value)


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
def test_trec_rejects_missing_id_only_in_reordered_contexts(evaluator):
    original = [SimpleNamespace(id="p1", score=9.0)]
    reordered = [SimpleNamespace(id=None, score=9.0)]
    doc = SimpleNamespace(id="q1", contexts=original, reorder_contexts=reordered)
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    assert export() == "q1 Q0 p1 1 9.0 bm25"
    with pytest.raises(ValueError, match="context id"):
        export(use_reordered=True)


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
def test_trec_breaks_score_ties_in_input_order(evaluator):
    # trec_eval would put Z ahead of A on equal scores, ignoring the rank column.
    contexts = [
        SimpleNamespace(id="A", score=2.0),
        SimpleNamespace(id="Z", score=2.0),
        SimpleNamespace(id="C", score=10.0),
    ]
    doc = SimpleNamespace(id=1, contexts=contexts, reorder_contexts=None)
    metric = evaluator([doc])
    export = metric._generate_trec if evaluator is RetrieverMetrics else metric.generate_trec_format

    rows = [line.split() for line in export().splitlines()]
    scores = {row[2]: float(row[4]) for row in rows}
    assert scores["C"] > scores["A"] > scores["Z"]
    assert [ctx.score for ctx in contexts] == [2.0, 2.0, 10.0]
