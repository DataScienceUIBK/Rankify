"""RetrieverMetrics.ragas_retriever must use ragas classes that exist and return scalar scores."""

from types import SimpleNamespace

import pytest

pytest.importorskip("ragas")
pd = pytest.importorskip("pandas")

import ragas

from rankify.metrics.retriever_metrics import RetrieverMetrics


class _Judge:
    def build(self):
        return object(), object()


class _Result:
    def __init__(self, metrics):
        self.names = [m.name for m in metrics]

    def to_pandas(self):
        return pd.DataFrame({name: [0.5, float("nan"), 1.0] for name in self.names})


def _documents():
    return [
        SimpleNamespace(
            question=SimpleNamespace(question=f"q{i}"),
            answers=SimpleNamespace(answers=["a"]),
            contexts=[SimpleNamespace(text="ctx")],
            reorder_contexts=None,
        )
        for i in range(3)
    ]


@pytest.mark.parametrize("with_entities", [False, True])
def test_ragas_retriever_scores(monkeypatch, with_entities):
    monkeypatch.setattr(ragas, "evaluate", lambda ds, metrics, **kwargs: _Result(metrics))

    out = RetrieverMetrics(_documents()).ragas_retriever(
        ["p"] * 3, _Judge(), with_entities=with_entities
    )

    assert out["ragas_context_precision"] == pytest.approx(0.75)
    assert out["ragas_context_recall"] == pytest.approx(0.75)
    assert ("ragas_context_entities_recall" in out) is with_entities
