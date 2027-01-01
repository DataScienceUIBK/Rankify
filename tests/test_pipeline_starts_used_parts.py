"""Each pipeline method should start only the parts it uses."""

import sys
import types

import pytest

from rankify.pipeline import Pipeline


@pytest.fixture
def started(monkeypatch):
    """Replace the real parts, and return the names of the ones that were started."""
    names = []

    class Retriever:
        def __init__(self, **kwargs):
            names.append("retriever")

        def retrieve(self, documents):
            return documents

    class Reranking:
        def __init__(self, **kwargs):
            names.append("reranker")

        def rank(self, documents):
            return documents

    class Generator:
        def __init__(self, **kwargs):
            names.append("generator")

        def generate(self, documents):
            return ["answer"]

    for package, module, part in [
        ("rankify.retrievers", "retriever", Retriever),
        ("rankify.models", "reranking", Reranking),
        ("rankify.generator", "generator", Generator),
    ]:
        stub = types.ModuleType(f"{package}.{module}")
        setattr(stub, part.__name__, part)
        monkeypatch.setitem(sys.modules, package, types.ModuleType(package))
        monkeypatch.setitem(sys.modules, stub.__name__, stub)
    return names


@pytest.mark.parametrize(
    "task, method, arguments, expected",
    [
        ("rerank", "rerank", ["query", ["passage"]], ["reranker"]),
        ("rag", "rerank", ["query", ["passage"]], ["reranker"]),
        ("rerank", "retrieve", ["query"], ["retriever"]),
        ("rag", "retrieve", ["query"], ["retriever"]),
        ("rag", "generate", ["query", ["passage"]], ["generator"]),
        ("search", "run", ["query"], ["retriever"]),
        ("rerank", "run", ["query"], ["retriever", "reranker"]),
        ("rag", "run", ["query"], ["retriever", "reranker", "generator"]),
    ],
)
def test_a_method_starts_only_what_it_uses(started, task, method, arguments, expected):
    getattr(Pipeline(task), method)(*arguments)

    assert started == expected


def test_a_part_is_started_once(started):
    rag = Pipeline("rag")

    rag.rerank("query", ["passage"])
    rag.run("query")
    rag.run("query")

    assert sorted(started) == ["generator", "reranker", "retriever"]


@pytest.mark.parametrize(
    "task, method, message",
    [("search", "rerank", "No reranker configured"), ("rerank", "generate", "No generator configured")],
)
def test_a_part_the_task_does_not_have(started, task, method, message):
    with pytest.raises(ValueError, match=message):
        getattr(Pipeline(task), method)("query", ["passage"])

    assert started == []
