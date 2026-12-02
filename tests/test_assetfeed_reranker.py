"""Unit tests for the AssetFeed API reranker. The HTTP call is mocked, no network access."""

import json
import unittest
from unittest.mock import MagicMock, patch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.apiranker import ASSETFEED_MAX_DOCUMENTS, APIRanker


def _response(results):
    response = MagicMock()
    response.json.return_value = {"results": results}
    return response


class AssetFeedRerankerTest(unittest.TestCase):
    def _ranker(self):
        return APIRanker(method="apiranker", model_name="assetfeed", api_key="secret")

    def test_request_and_reorder(self):
        contexts = [Context(text=f"text {i}", id=str(i)) for i in range(3)]
        document = Document(question=Question("q"), answers=Answer([]), contexts=contexts)
        ranker = self._ranker()
        with patch("rankify.models.apiranker.requests.post") as post:
            post.return_value = _response(
                [{"index": 2, "relevance_score": 0.9}, {"index": 0, "relevance_score": 0.4}, {"index": 1, "relevance_score": 0.1}]
            )
            ranker.rank([document])

        args, kwargs = post.call_args
        self.assertEqual(args[0], "https://api.assetfeed.com/api/v1/models/rerank")
        self.assertEqual(kwargs["headers"]["Authorization"], "Bearer secret")
        body = json.loads(kwargs["data"])
        self.assertEqual(body["model"], "assetfeed/assetfeed-rerank-v1")
        self.assertEqual(body["documents"], ["text 0", "text 1", "text 2"])
        self.assertEqual(body["top_n"], 3)
        self.assertNotIn("return_documents", body)
        self.assertEqual([c.id for c in document.reorder_contexts], ["2", "0", "1"])
        self.assertEqual(document.reorder_contexts[0].score, 0.9)

    def test_clamps_to_api_limit(self):
        contexts = [Context(text=f"text {i}", id=str(i)) for i in range(ASSETFEED_MAX_DOCUMENTS + 5)]
        document = Document(question=Question("q"), answers=Answer([]), contexts=contexts)
        ranker = self._ranker()
        with patch("rankify.models.apiranker.requests.post") as post:
            post.return_value = _response([{"index": 1, "relevance_score": 0.8}, {"index": 0, "relevance_score": 0.2}])
            ranker.rank([document])

        body = json.loads(post.call_args.kwargs["data"])
        self.assertEqual(len(body["documents"]), ASSETFEED_MAX_DOCUMENTS)
        self.assertEqual(body["top_n"], ASSETFEED_MAX_DOCUMENTS)
        ids = [c.id for c in document.reorder_contexts]
        self.assertEqual(ids[:2], ["1", "0"])
        self.assertEqual(len(ids), ASSETFEED_MAX_DOCUMENTS + 5)
        self.assertEqual(ids[-5:], [str(i) for i in range(ASSETFEED_MAX_DOCUMENTS, ASSETFEED_MAX_DOCUMENTS + 5)])

    def test_empty_contexts_makes_no_request(self):
        document = Document(question=Question("q"), answers=Answer([]), contexts=[])
        with patch("rankify.models.apiranker.requests.post") as post:
            self._ranker().rank([document])
        post.assert_not_called()


if __name__ == "__main__":
    unittest.main()
