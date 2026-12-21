"""APIRanker must not overwrite the retrieval scores in document.contexts. No network access."""

from unittest.mock import MagicMock, patch

import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.metrics.metrics import Metrics
from rankify.models.apiranker import ASSETFEED_MAX_DOCUMENTS, APIRanker

RETRIEVAL_SCORES = [30.0, 20.0, 10.0]

# Each provider's response ranks context 2 first, then 0, and leaves out context 1.
RESPONSES = {
    "cohere": {"results": [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}]},
    "jina": {
        "results": [
            {"index": 2, "relevance_score": 0.9, "document": {"text": "text 2"}},
            {"index": 0, "relevance_score": 0.4, "document": {"text": "text 0"}},
        ]
    },
    "voyage": {
        "data": [
            {"index": 2, "relevance_score": 0.9, "document": "text 2"},
            {"index": 0, "relevance_score": 0.4, "document": "text 0"},
        ]
    },
    "mixedbread.ai": {"data": [{"index": 2, "score": 0.9, "input": "text 2"}, {"index": 0, "score": 0.4, "input": "text 0"}]},
    "assetfeed": {"results": [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}]},
}


def _document(scores=RETRIEVAL_SCORES):
    contexts = [Context(text=f"text {i}", id=str(i), score=score) for i, score in enumerate(scores)]
    return Document(question=Question("q"), answers=Answer([]), contexts=contexts, id="q1")


def _rank(provider, payload, document):
    response = MagicMock(ok=True)
    response.json.return_value = payload
    with patch("rankify.models.apiranker.requests.post", return_value=response):
        APIRanker(method="apiranker", model_name=provider, api_key="k").rank([document])


@pytest.mark.parametrize("provider", sorted(RESPONSES))
def test_retrieval_scores_are_kept(provider):
    document = _document()
    originals = list(document.contexts)
    _rank(provider, RESPONSES[provider], document)

    assert [c.score for c in document.contexts] == RETRIEVAL_SCORES
    assert document.contexts == originals
    assert [(c.id, c.score) for c in document.reorder_contexts] == [("2", 0.9), ("0", 0.4), ("1", 20.0)]
    assert not any(r is c for r in document.reorder_contexts for c in document.contexts)


@pytest.mark.parametrize("provider", sorted(RESPONSES))
def test_original_run_is_unchanged_by_reranking(provider):
    document = _document()
    before = Metrics([document]).generate_trec_format(use_reordered=False)
    _rank(provider, RESPONSES[provider], document)

    assert Metrics([document]).generate_trec_format(use_reordered=False) == before


@pytest.mark.parametrize("provider", ["cohere", "assetfeed"])
def test_repeated_index_is_kept_once(provider):
    document = _document()
    payload = {"results": [{"index": 1, "relevance_score": 0.9}, {"index": 1, "relevance_score": 0.8}]}
    _rank(provider, payload, document)

    assert [(c.id, c.score) for c in document.reorder_contexts] == [("1", 0.9), ("0", 30.0), ("2", 10.0)]


def test_assetfeed_skips_missing_and_out_of_range_indices():
    document = _document()
    payload = {
        "results": [
            {"index": -1, "relevance_score": 0.99},
            {"index": 3, "relevance_score": 0.98},
            {"relevance_score": 0.97},
            {"index": 2, "relevance_score": 0.9},
        ]
    }
    _rank("assetfeed", payload, document)

    assert [(c.id, c.score) for c in document.reorder_contexts] == [("2", 0.9), ("0", 30.0), ("1", 20.0)]


def test_identical_texts_without_index_map_to_different_contexts():
    document = Document(
        question=Question("q"),
        answers=Answer([]),
        contexts=[Context(text="same", id="0", score=2.0), Context(text="same", id="1", score=1.0)],
    )
    payload = {"results": [{"relevance_score": 0.9, "document": {"text": "same"}}, {"relevance_score": 0.3, "document": {"text": "same"}}]}
    _rank("jina", payload, document)

    assert [(c.id, c.score) for c in document.reorder_contexts] == [("0", 0.9), ("1", 0.3)]
    assert [c.score for c in document.contexts] == [2.0, 1.0]


def test_assetfeed_contexts_past_the_limit_are_copied():
    scores = [float(1000 - i) for i in range(ASSETFEED_MAX_DOCUMENTS + 3)]
    document = _document(scores)
    _rank("assetfeed", {"results": [{"index": 5, "relevance_score": 0.7}]}, document)

    assert [c.score for c in document.contexts] == scores
    assert len(document.reorder_contexts) == len(scores)
    assert (document.reorder_contexts[0].id, document.reorder_contexts[0].score) == ("5", 0.7)
    tail = document.reorder_contexts[-3:]
    assert [c.score for c in tail] == scores[-3:]
    assert not any(r is c for r in tail for c in document.contexts)
