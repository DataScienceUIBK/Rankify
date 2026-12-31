"""The RAG pipeline should generate from the best ``top_k`` reranked contexts."""

import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.pipeline import Pipeline


class FakeRetriever:
    def retrieve(self, documents):
        for document in documents:
            document.contexts = [Context(id=str(i), text=f"passage {i}", score=10.0 - i) for i in range(4)]
        return documents


class ReversingReranker:
    def rank(self, documents):
        for document in documents:
            document.reorder_contexts = document.contexts[::-1]
        return documents


class NoOpReranker:
    """Some rerankers leave ``reorder_contexts`` unset when they skip a document."""

    def rank(self, documents):
        return documents


class RecordingGenerator:
    def __init__(self):
        self.seen = []

    def generate(self, documents):
        self.seen.append([[context.id for context in document.contexts] for document in documents])
        return ["answer"] * len(documents)


def make_pipeline(reranker, top_k):
    pipeline = Pipeline("rag", top_k=top_k)
    pipeline._retriever = FakeRetriever()
    pipeline._reranker = reranker
    pipeline._generator = RecordingGenerator()
    pipeline._initialized = True
    return pipeline


@pytest.mark.parametrize(
    "top_k, expected",
    [(2, ["3", "2"]), (10, ["3", "2", "1", "0"])],
)
def test_generator_receives_top_reranked_contexts(top_k, expected):
    pipeline = make_pipeline(ReversingReranker(), top_k)

    result = pipeline("What is Python?")

    assert result.answers == ["answer"]
    assert pipeline._generator.seen == [[expected]]


def test_result_keeps_all_retrieved_and_reranked_contexts():
    pipeline = make_pipeline(ReversingReranker(), top_k=2)

    document = pipeline("What is Python?").documents[0]

    assert [context.id for context in document.contexts] == ["0", "1", "2", "3"]
    assert [context.id for context in document.reorder_contexts] == ["3", "2", "1", "0"]


def test_top_k_applies_when_the_reranker_skips_a_document():
    pipeline = make_pipeline(NoOpReranker(), top_k=2)

    pipeline("What is Python?")

    assert pipeline._generator.seen == [[["0", "1"]]]


def test_every_query_and_document_is_limited():
    pipeline = make_pipeline(ReversingReranker(), top_k=1)
    documents = [
        Document(Question("First?"), Answer([]), []),
        Document(Question("Second?"), Answer([]), []),
    ]

    pipeline(["First?", "Third?"], documents)

    assert pipeline._generator.seen == [[["3"], ["3"]], [["3"], ["3"]]]


@pytest.mark.parametrize(
    "task, arguments, expected",
    [("rag", {}, 5), ("rag", {"top_k": 8}, 8), ("rerank", {}, 10), ("search", {}, 10)],
)
def test_top_k_defaults_to_the_value_of_the_task(task, arguments, expected):
    assert Pipeline(task, **arguments).config["top_k"] == expected
