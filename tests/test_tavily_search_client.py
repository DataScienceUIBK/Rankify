"""Offline tests for the Tavily web search client."""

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

from rankify.tools.websearch.serp.TavilyApiClient import (  # noqa: E402
    TAVILY_SEARCH_URL,
    TavilyApiClient,
)


def _response(payload, status=200):
    resp = mock.Mock()
    resp.status_code = status
    resp.is_redirect = 300 <= status < 400
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status} for url: {TAVILY_SEARCH_URL}",
                                                               response=resp)
    else:
        resp.raise_for_status.return_value = None
    return resp


SAMPLE = {
    "query": "what is rag",
    "results": [
        {"title": "RAG explained", "url": "https://example.com/rag",
         "content": "Retrieval-augmented generation", "score": 0.95,
         "published_date": "2026-11-01"},
        {"title": "No URL", "url": "", "content": "dropped"},
        {"title": None, "url": " https://example.org/b ", "content": None},
        {"title": 7, "url": 7, "content": "dropped"},
        {"title": "Script", "url": "javascript:alert(1)", "content": "dropped"},
        "not a row",
    ],
    "response_time": 0.42,
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)


def test_requires_a_key():
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        TavilyApiClient()
    with pytest.raises(ValueError, match="TAVILY_API_KEY"):
        TavilyApiClient(api_key="   ")


def test_request_shape_and_mapping(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test")
    client = TavilyApiClient()
    with mock.patch("requests.post", return_value=_response(SAMPLE)) as post:
        result = client.search_web("  what is rag  ", num_results=5)
    kwargs = post.call_args.kwargs
    assert kwargs["url"] == TAVILY_SEARCH_URL
    assert kwargs["json"] == {"query": "what is rag", "max_results": 5, "search_depth": "basic"}
    assert kwargs["headers"]["Authorization"] == "Bearer tvly-test"
    assert kwargs["allow_redirects"] is False
    assert "tvly-test" not in str(kwargs["json"])
    assert result.is_success
    assert result.error is None
    assert result.data == {
        "organic": [
            {"title": "RAG explained", "link": "https://example.com/rag",
             "snippet": "Retrieval-augmented generation", "date": "2026-11-01"},
            {"title": "", "link": "https://example.org/b", "snippet": ""},
        ],
        "topStories": [],
        "images": [],
        "answerBox": None,
        "peopleAlsoAsk": None,
        "relatedSearches": None,
    }


def test_explicit_key_wins_over_env(monkeypatch):
    monkeypatch.setenv("TAVILY_API_KEY", "from-env")
    client = TavilyApiClient(api_key="explicit")
    with mock.patch("requests.post", return_value=_response(SAMPLE)) as post:
        client.search_web("q")
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer explicit"


def test_num_results_clamping():
    client = TavilyApiClient(api_key="k")
    rows = [{"title": f"T{i}", "url": f"https://e.example/{i}", "content": ""} for i in range(25)]
    with mock.patch("requests.post", return_value=_response({"results": rows})) as post:
        assert len(client.search_web("q", num_results=0).data["organic"]) == 1
        assert post.call_args.kwargs["json"]["max_results"] == 1
        assert len(client.search_web("q", num_results=1).data["organic"]) == 1
        assert post.call_args.kwargs["json"]["max_results"] == 1
        assert len(client.search_web("q", num_results=500).data["organic"]) == 20
        assert post.call_args.kwargs["json"]["max_results"] == 20
        assert len(client.search_web("q", num_results="bad").data["organic"]) == 10
        assert post.call_args.kwargs["json"]["max_results"] == 10
        assert len(client.search_web("q", num_results=None).data["organic"]) == 10
        assert post.call_args.kwargs["json"]["max_results"] == 10


def test_long_query_is_cut_to_a_defensive_limit():
    # 2000 chars is a defensive client guard, not a documented Tavily limit.
    client = TavilyApiClient(api_key="k")
    with mock.patch("requests.post", return_value=_response({"results": []})) as post:
        client.search_web("x" * 2500)
    assert len(post.call_args.kwargs["json"]["query"]) == 2000


def test_blank_query_makes_no_request():
    client = TavilyApiClient(api_key="k")
    with mock.patch("requests.post") as post:
        result = client.search_web("   ")
        assert client.search_web(None).error == "query is required"
    assert not result.is_success
    assert result.error == "query is required"
    post.assert_not_called()


@pytest.mark.parametrize("status", [401, 429, 500])
def test_http_error_reports_status_without_url_or_key(status):
    client = TavilyApiClient(api_key="secret-key")
    with mock.patch("requests.post", return_value=_response({"error": "failed"}, status=status)):
        result = client.search_web("private query")
    assert not result.is_success
    assert result.data is None
    assert result.error == f"Tavily API request failed (HTTP {status})"
    assert "secret-key" not in result.error and "private" not in result.error


def test_redirect_is_refused():
    client = TavilyApiClient(api_key="k")
    with mock.patch("requests.post", return_value=_response({}, status=302)):
        result = client.search_web("q")
    assert not result.is_success
    assert result.data is None
    assert "redirect" in result.error


def test_network_error_names_only_the_error_type():
    client = TavilyApiClient(api_key="k")
    with mock.patch("requests.post", side_effect=requests.ConnectionError("https://api.tavily.com/search?secret")):
        result = client.search_web("secret")
    assert not result.is_success
    assert result.error == "Tavily API request failed: ConnectionError"


def test_unexpected_body_is_an_error_not_an_empty_search():
    client = TavilyApiClient(api_key="k")
    with mock.patch("requests.post", return_value=_response({"detail": "proxy page"})):
        result = client.search_web("q")
        assert not result.is_success
        assert result.error == "Tavily API returned an unexpected response"
    with mock.patch("requests.post", return_value=_response({"results": []})):
        result = client.search_web("q")
        assert result.is_success and result.error is None and result.data["organic"] == []


def test_factory_selects_tavily_with_the_passed_key():
    # Tools.py imports the scraping pipeline (pyserini, crawl4ai); stub it when those are not installed.
    stubs = {}
    try:
        import rankify.tools.websearch.context.build_search_context  # noqa: F401
    except Exception:
        stub = types.ModuleType("rankify.tools.websearch.context.build_search_context")
        stub.build_search_context = None
        stubs["rankify.tools.websearch.context.build_search_context"] = stub
    if "nest_asyncio" not in sys.modules:
        try:
            import nest_asyncio  # noqa: F401
        except ImportError:
            stubs["nest_asyncio"] = types.ModuleType("nest_asyncio")
    with mock.patch.dict(sys.modules, stubs):
        from rankify.tools.Tools import WebSearchTool

        tool = WebSearchTool(search_provider="Tavily", search_provider_api_key="tvly-key")
        tool.setup()
        assert isinstance(tool.search_client, TavilyApiClient)
        assert tool.search_client.header["Authorization"] == "Bearer tvly-key"
