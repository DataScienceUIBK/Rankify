"""EchoRankReranker must not overwrite the retrieval scores in document.contexts. No model downloads."""

from unittest.mock import patch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.echorank import EchoRankReranker

RETRIEVAL_SCORES = [30.0, 20.0, 10.0]


def _reranker():
    # Bypass __init__ so no transformers pipelines are created
    reranker = EchoRankReranker.__new__(EchoRankReranker)
    reranker.budget_tokens = 4000
    reranker.budget_split_x = 0.5
    reranker.budget_split_y = 0.5
    reranker.total_passages = 50
    reranker.binary_prompt_head_len = 15
    reranker.binary_output_possible_len = 1
    reranker.prp_prompt_head_len = 25
    reranker.prp_output_possible_len = 2
    return reranker


def _document():
    contexts = [Context(text=f"text {i}", id=str(i), score=score) for i, score in enumerate(RETRIEVAL_SCORES)]
    return Document(question=Question("q"), answers=Answer([]), contexts=contexts, id="q1")


def test_retrieval_scores_are_kept():
    reranker = _reranker()
    document = _document()
    originals = list(document.contexts)

    with patch.object(reranker, "_get_binary_response", return_value="yes"), patch.object(
        reranker, "_get_pairwise_response", return_value="passage a"
    ):
        reranker.rank([document])

    assert [c.score for c in document.contexts] == RETRIEVAL_SCORES
    assert document.contexts == originals
    assert [c.id for c in document.reorder_contexts] == ["0", "1", "2"]
    assert [c.score for c in document.reorder_contexts] == [1.0, 1.0 - 1 / 3, 1.0 - 2 / 3]
    assert not any(r is c for r in document.reorder_contexts for c in document.contexts)
