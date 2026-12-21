"""Unit tests for how APIRanker maps rerank responses back to contexts. The HTTP call is mocked, no network access."""

import json
import unittest
from unittest.mock import MagicMock, patch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.apiranker import APIRanker


def _response(payload):
    response = MagicMock()
    response.json.return_value = payload
    return response


def _document(texts=None):
    texts = texts or [f"text {i}" for i in range(3)]
    contexts = [Context(text=text, id=str(i)) for i, text in enumerate(texts)]
    return Document(question=Question("q"), answers=Answer([]), contexts=contexts)


def _rank(provider, payload, document):
    ranker = APIRanker(method="apiranker", model_name=provider, api_key="k")
    with patch("rankify.models.apiranker.requests.post") as post:
        post.return_value = _response(payload)
        ranker.rank([document])
    return post


class APIRankerParsingTest(unittest.TestCase):
    def test_cohere_results_without_document(self):
        document = _document()
        post = _rank(
            "cohere",
            {
                "results": [
                    {"index": 2, "relevance_score": 0.9},
                    {"index": 0, "relevance_score": 0.4},
                    {"index": 1, "relevance_score": 0.1},
                ]
            },
            document,
        )
        body = json.loads(post.call_args.kwargs["data"])
        self.assertNotIn("return_documents", body)
        self.assertEqual([c.id for c in document.reorder_contexts], ["2", "0", "1"])
        self.assertEqual([c.score for c in document.reorder_contexts], [0.9, 0.4, 0.1])

    def test_mixedbread_data_with_index_and_input(self):
        document = _document()
        post = _rank(
            "mixedbread.ai",
            {
                "data": [
                    {"index": 1, "score": 0.8, "input": "text 1", "object": "text_document"},
                    {"index": 2, "score": 0.5, "input": "text 2", "object": "text_document"},
                    {"index": 0, "score": 0.2, "input": "text 0", "object": "text_document"},
                ]
            },
            document,
        )
        body = json.loads(post.call_args.kwargs["data"])
        self.assertTrue(body["return_input"])
        self.assertEqual([c.id for c in document.reorder_contexts], ["1", "2", "0"])
        self.assertEqual([c.score for c in document.reorder_contexts], [0.8, 0.5, 0.2])

    def test_identical_texts_are_both_kept(self):
        document = _document(["same", "same", "other"])
        _rank(
            "jina",
            {
                "results": [
                    {"index": 1, "relevance_score": 0.7, "document": {"text": "same"}},
                    {"index": 0, "relevance_score": 0.6, "document": {"text": "same"}},
                    {"index": 2, "relevance_score": 0.1, "document": {"text": "other"}},
                ]
            },
            document,
        )
        self.assertEqual([c.id for c in document.reorder_contexts], ["1", "0", "2"])
        self.assertEqual([c.score for c in document.reorder_contexts], [0.7, 0.6, 0.1])

    def test_voyage_document_as_string(self):
        document = _document()
        _rank(
            "voyage",
            {
                "data": [
                    {"index": 1, "document": "text 1", "relevance_score": 0.9},
                    {"index": 0, "document": "text 0", "relevance_score": 0.3},
                ]
            },
            document,
        )
        self.assertEqual([c.id for c in document.reorder_contexts], ["1", "0", "2"])
        self.assertEqual(document.reorder_contexts[0].score, 0.9)

    def test_text_fallback_without_index(self):
        document = _document()
        _rank(
            "jina",
            {
                "results": [
                    {"document": {"text": "text 2"}, "relevance_score": 0.9},
                    {"document": {"text": "text 0"}, "relevance_score": 0.4},
                ]
            },
            document,
        )
        self.assertEqual([c.id for c in document.reorder_contexts], ["2", "0", "1"])


if __name__ == "__main__":
    unittest.main()
