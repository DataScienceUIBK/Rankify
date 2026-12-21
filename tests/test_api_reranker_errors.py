"""APIRanker must report provider errors clearly instead of failing while parsing them. No network access."""

import json
from unittest.mock import patch

import pytest
import requests

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.apiranker import APIRanker


def _response(status, body, content_type="application/json"):
    response = requests.Response()
    response.status_code = status
    response._content = body.encode()
    response.headers["Content-Type"] = content_type
    response.url = "https://api.example/rerank"
    return response


def _rank(provider, response):
    document = Document(Question("q"), Answer([]), [Context(text="a", id="1"), Context(text="b", id="2")])
    ranker = APIRanker(method="apiranker", model_name=provider, api_key="k")
    with patch("rankify.models.apiranker.requests.post", return_value=response):
        ranker.rank([document])
    return document


@pytest.mark.parametrize("provider", ["cohere", "jina", "voyage", "mixedbread.ai"])
def test_http_error_raises_with_provider_message(provider):
    response = _response(401, json.dumps({"message": "invalid api token"}))
    with pytest.raises(requests.HTTPError, match="HTTP 401.*invalid api token") as error:
        _rank(provider, response)
    assert error.value.response is response


def test_html_error_page_raises_http_error_not_json_error():
    response = _response(502, "<html><body>Bad gateway</body></html>", "text/html")
    with pytest.raises(requests.HTTPError, match="HTTP 502.*Bad gateway"):
        _rank("cohere", response)


def test_unexpected_success_body_raises_clear_error():
    response = _response(200, json.dumps({"message": "something changed"}))
    with pytest.raises(ValueError, match="Unexpected cohere rerank response"):
        _rank("cohere", response)


def test_successful_response_still_reranks():
    response = _response(200, json.dumps({"results": [
        {"index": 1, "relevance_score": 0.9},
        {"index": 0, "relevance_score": 0.2},
    ]}))
    document = _rank("cohere", response)
    assert [c.id for c in document.reorder_contexts] == ["2", "1"]
