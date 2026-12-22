"""Offline tests for the Firecrawl web search and scrape client."""

import sys
import types
from pathlib import Path
from unittest import mock

import pytest
import requests

# Register bare package stubs so the client loads without running `rankify/__init__.py`,
# which imports the full pipeline and its ML dependencies.
ROOT = Path(__file__).resolve().parents[1]
for name in (
    "rankify",
    "rankify.tools",
    "rankify.tools.websearch",
    "rankify.tools.websearch.serp",
    "rankify.tools.websearch.models",
):
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = pkg

from rankify.tools.websearch.serp.FirecrawlApiClient import (  # noqa: E402
    FIRECRAWL_ORIGIN,
    FIRECRAWL_SCRAPE_URL,
    FIRECRAWL_SEARCH_URL,
    FirecrawlApiClient,
)


def _response(payload, status=200):
    resp = mock.Mock()
    resp.status_code = status
    resp.is_redirect = 300 <= status < 400
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(
            f"{status} for url: {FIRECRAWL_SEARCH_URL}", response=resp
        )
    else:
        resp.raise_for_status.return_value = None
    return resp


SAMPLE = {
    "success": True,
    "data": {
        "web": [
            {
                "title": "RAG explained",
                "url": "https://example.com/rag",
                "description": "Retrieval-augmented generation",
                "date": "2026-11-01",
                "markdown": "# RAG explained\n\nFull markdown body.",
            },
            {"title": "No URL", "url": "", "description": "dropped"},
            {"title": None, "url": " https://example.org/b ", "description": None},
            {"title": 7, "url": 7, "description": "dropped"},
            {"title": "Script", "url": "javascript:alert(1)", "description": "dropped"},
            "not a row",
        ]
    },
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("FIRECRAWL_API_KEY", raising=False)
    monkeypatch.delenv("FIRECRAWL_API_URL", raising=False)


def test_keyless_mode_omits_authorization_header():
    client = FirecrawlApiClient()
    with mock.patch("requests.post", return_value=_response(SAMPLE)) as post:
        result = client.search_web("what is rag", num_results=5)
    kwargs = post.call_args.kwargs
    assert kwargs["url"] == FIRECRAWL_SEARCH_URL
    assert "Authorization" not in kwargs["headers"]
    assert kwargs["json"] == {"query": "what is rag", "limit": 5, "origin": FIRECRAWL_ORIGIN}
    assert kwargs["allow_redirects"] is False
    assert result.is_success
    assert result.data["organic"] == [
        {
            "title": "RAG explained",
            "link": "https://example.com/rag",
            "snippet": "Retrieval-augmented generation",
            "date": "2026-11-01",
            "markdown": "# RAG explained\n\nFull markdown body.",
        },
        {"title": "", "link": "https://example.org/b", "snippet": ""},
    ]


def test_request_shape_with_env_key_country_and_scrape_options(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "fc-test-key")
    client = FirecrawlApiClient()
    with mock.patch("requests.post", return_value=_response(SAMPLE)) as post:
        result = client.search_web(
            "  what is rag  ",
            num_results=5,
            search_location="us",
            scrape_formats=["markdown"],
        )
    kwargs = post.call_args.kwargs
    assert kwargs["headers"]["Authorization"] == "Bearer fc-test-key"
    assert kwargs["json"] == {
        "query": "what is rag",
        "limit": 5,
        "origin": FIRECRAWL_ORIGIN,
        "country": "US",
        "scrapeOptions": {"formats": ["markdown"]},
    }
    assert result.error is None


def test_explicit_key_wins_and_location_string_is_forwarded(monkeypatch):
    monkeypatch.setenv("FIRECRAWL_API_KEY", "from-env")
    client = FirecrawlApiClient(api_key="explicit-key", base_url="https://selfhosted.example/v2/")
    with mock.patch("requests.post", return_value=_response(SAMPLE)) as post:
        client.search_web("q", search_location="Germany")
    kwargs = post.call_args.kwargs
    assert kwargs["url"] == "https://selfhosted.example/v2/search"
    assert kwargs["headers"]["Authorization"] == "Bearer explicit-key"
    assert kwargs["json"]["location"] == "Germany"
    assert "country" not in kwargs["json"]


def test_results_and_query_length_are_bounded():
    client = FirecrawlApiClient(api_key="fc-k")
    rows = [{"title": f"T{i}", "url": f"https://e.example/{i}", "description": ""} for i in range(120)]
    with mock.patch("requests.post", return_value=_response({"success": True, "data": {"web": rows}})) as post:
        assert len(client.search_web("q", num_results=3).data["organic"]) == 3
        assert len(client.search_web("q", num_results=500).data["organic"]) == 100
        assert len(client.search_web("q", num_results=0).data["organic"]) == 1
        assert len(client.search_web("q", num_results=None).data["organic"]) == 10
        client.search_web("x" * 700)
    assert len(post.call_args.kwargs["json"]["query"]) == 500


def test_blank_query_makes_no_request():
    client = FirecrawlApiClient()
    with mock.patch("requests.post") as post:
        assert client.search_web("   ").error == "query is required"
        assert client.search_web(None).error == "query is required"
    post.assert_not_called()


def test_http_errors_and_redirects_do_not_leak_key():
    client = FirecrawlApiClient(api_key="fc-secret-key")
    with mock.patch("requests.post", return_value=_response({"error": "bad key"}, status=401)):
        result = client.search_web("private query")
    assert result.error == "Firecrawl API request failed (HTTP 401)"
    assert "fc-secret-key" not in result.error and "private" not in result.error

    with mock.patch("requests.post", return_value=_response({}, status=302)):
        assert "redirect" in client.search_web("q").error

    keyless = FirecrawlApiClient()
    with mock.patch("requests.post", return_value=_response({}, status=429)):
        err = keyless.search_web("q").error
    assert "HTTP 429" in err and "FIRECRAWL_API_KEY" in err


def test_network_and_unexpected_body_errors():
    client = FirecrawlApiClient(api_key="k")
    with mock.patch("requests.post", side_effect=requests.ConnectionError("secret")):
        assert client.search_web("q").error == "Firecrawl API request failed: ConnectionError"
    with mock.patch("requests.post", return_value=_response({"success": False, "error": "rate limit"})):
        assert client.search_web("q").error == "Firecrawl API error: rate limit"
    with mock.patch("requests.post", return_value=_response({"detail": "proxy page"})):
        assert client.search_web("q").error == "Firecrawl API returned an unexpected response"
    with mock.patch("requests.post", return_value=_response({"success": True, "data": {"web": []}})):
        res = client.search_web("q")
    assert res.error is None and res.data["organic"] == []


def test_scrape_url_returns_markdown_and_validates_url():
    client = FirecrawlApiClient(api_key="fc-k")
    with mock.patch("requests.post") as post:
        assert "http://" in client.scrape_url("ftp://example.com").error
    post.assert_not_called()

    scrape_payload = {"success": True, "data": {"markdown": "# Hello", "metadata": {"title": "Hello"}}}
    with mock.patch("requests.post", return_value=_response(scrape_payload)) as post:
        res = client.scrape_url("https://example.com/paper", formats=["markdown"])
    kwargs = post.call_args.kwargs
    assert kwargs["url"] == FIRECRAWL_SCRAPE_URL
    assert kwargs["json"] == {
        "url": "https://example.com/paper",
        "formats": ["markdown"],
        "origin": FIRECRAWL_ORIGIN,
    }
    assert kwargs["allow_redirects"] is False
    assert res.is_success and res.data["markdown"] == "# Hello"


def test_factory_selects_firecrawl_and_keeps_serper_default(monkeypatch):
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

        assert WebSearchTool().search_provider == "serper"
        tool = WebSearchTool(search_provider="Firecrawl", search_provider_api_key="fc-key")
        tool.setup()
        assert isinstance(tool.search_client, FirecrawlApiClient)
        assert tool.search_client.header["Authorization"] == "Bearer fc-key"
