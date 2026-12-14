"""Offline tests for the Keenable web search client."""

import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import requests

# Register bare package stubs so the client loads without running `rankify/__init__.py`,
# which imports the full pipeline and its ML dependencies.
ROOT = Path(__file__).resolve().parents[1]
for name in ("rankify", "rankify.tools", "rankify.tools.websearch", "rankify.tools.websearch.serp",
             "rankify.tools.websearch.models"):
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = pkg

from rankify.tools.websearch.serp.KeenableApiClient import (  # noqa: E402
    KEENABLE_PUBLIC_SEARCH_URL,
    KEENABLE_SEARCH_URL,
    KeenableApiClient,
)


def _response(payload):
    resp = mock.Mock()
    resp.json.return_value = payload
    resp.raise_for_status.return_value = None
    return resp


SAMPLE = {
    "query": "what is rag",
    "results": [
        {"title": "RAG explained", "url": "https://example.com/rag", "snippet": "Retrieval-augmented generation",
         "published_at": "2026-11-01T00:00:00Z"},
        {"title": "No URL", "url": "", "snippet": "dropped"},
        {"title": None, "url": "https://example.org/b", "snippet": None},
    ],
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("KEENABLE_API_KEY", raising=False)
    monkeypatch.delenv("KEENABLE_KEYLESS", raising=False)


def test_requires_key_unless_keyless():
    with pytest.raises(ValueError, match="KEENABLE_API_KEY"):
        KeenableApiClient()


def test_keyed_request_and_mapping(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "k-test")
    client = KeenableApiClient()
    with mock.patch("requests.post", return_value=_response(SAMPLE)) as post:
        result = client.search_web("what is rag", num_results=5)
    assert post.call_args.kwargs["url"] == KEENABLE_SEARCH_URL
    assert post.call_args.kwargs["headers"]["X-API-Key"] == "k-test"
    assert post.call_args.kwargs["json"] == {"query": "what is rag", "max_results": 5}
    assert result.is_success
    assert result.data["organic"] == [
        {"title": "RAG explained", "link": "https://example.com/rag", "snippet": "Retrieval-augmented generation",
         "date": "2026-11-01T00:00:00Z"},
        {"title": "", "link": "https://example.org/b", "snippet": ""},
    ]


def test_explicit_key_wins_over_env(monkeypatch):
    monkeypatch.setenv("KEENABLE_API_KEY", "from-env")
    client = KeenableApiClient(api_key="passed")
    assert client.header["X-API-Key"] == "passed"


def test_keyless_uses_public_endpoint(monkeypatch):
    monkeypatch.setenv("KEENABLE_KEYLESS", "1")
    client = KeenableApiClient()
    with mock.patch("requests.post", return_value=_response({"results": []})) as post:
        result = client.search_web("q", num_results=100)
    assert post.call_args.kwargs["url"] == KEENABLE_PUBLIC_SEARCH_URL
    assert post.call_args.kwargs["headers"]["X-Keenable-Title"] == "Rankify"
    assert "X-API-Key" not in post.call_args.kwargs["headers"]
    assert post.call_args.kwargs["json"]["max_results"] == 50
    assert result.is_success and result.data["organic"] == []


def test_empty_query_and_http_error(monkeypatch):
    client = KeenableApiClient(api_key="k")
    assert not client.search_web("   ").is_success
    with mock.patch("requests.post", side_effect=requests.ConnectionError("boom")):
        result = client.search_web("q")
    assert not result.is_success
    assert "Keenable API request failed" in result.error
