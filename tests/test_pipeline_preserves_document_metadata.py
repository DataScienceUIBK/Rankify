import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.metrics.retriever_metrics import RetrieverMetrics
from rankify.pipeline import Pipeline


class PassThrough:
    def retrieve(self, documents):
        return documents


class NoOpReranker:
    def rank(self, documents):
        return documents


@pytest.mark.parametrize("query", ["Capital of France?", "Capital of France", "Where is Paris"])
@pytest.mark.parametrize("query_id", [0, "q1"])
def test_pipeline_preserves_document_id_and_reranked_contexts(query, query_id):
    first = Context(id="1", text="London", has_answer=False, score=2.0)
    second = Context(id="2", text="Paris", has_answer=True, score=1.0)
    document = Document(Question("Capital of France?"), Answer(["Paris"]), [first, second], id=query_id)
    document.reorder_contexts = [second, first]
    pipeline = Pipeline("rerank")
    pipeline._retriever = PassThrough()
    pipeline._reranker = NoOpReranker()

    result = pipeline(query, documents=[document])
    output = result.documents[0]

    assert output.id == str(query_id)
    assert output.question.question == Question(query).question
    assert output.reorder_contexts == [second, first]
    assert RetrieverMetrics(result.documents).top_k_accuracy(1, use_reordered=True) == 100
    assert document.question.question == "Capital of France?"
