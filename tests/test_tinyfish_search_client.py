"""Offline tests for the TinyFish web search client."""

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

from rankify.tools.websearch.serp.TinyFishApiClient import (  # noqa: E402
    TINYFISH_SEARCH_URL,
    TinyFishApiClient,
)


def _response(payload, status=200):
    resp = mock.Mock()
    resp.status_code = status
    resp.is_redirect = 300 <= status < 400
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status} for url: {TINYFISH_SEARCH_URL}?query=q",
                                                               response=resp)
    else:
        resp.raise_for_status.return_value = None
    return resp


SAMPLE = {
    "query": "what is rag",
    "results": [
        {"position": 1, "site_name": "example", "title": "RAG explained", "url": "https://example.com/rag",
         "snippet": "Retrieval-augmented generation", "date": "2026-11-01"},
        {"position": 2, "title": "No URL", "url": "", "snippet": "dropped"},
        {"position": 3, "title": None, "url": " https://example.org/b ", "snippet": None},
        {"position": 4, "title": 7, "url": 7, "snippet": "dropped"},
        {"position": 5, "title": "Script", "url": "javascript:alert(1)", "snippet": "dropped"},
        "not a row",
    ],
    "total_results": 3,
    "page": 0,
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("TINYFISH_API_KEY", raising=False)


def test_requires_a_key():
    with pytest.raises(ValueError, match="TINYFISH_API_KEY"):
        TinyFishApiClient()
    with pytest.raises(ValueError, match="TINYFISH_API_KEY"):
        TinyFishApiClient(api_key="   ")


def test_request_shape_and_mapping(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEY", "tf-test")
    client = TinyFishApiClient()
    with mock.patch("requests.get", return_value=_response(SAMPLE)) as get:
        result = client.search_web("  what is rag  ", num_results=5, search_location="us")
    kwargs = get.call_args.kwargs
    assert kwargs["url"] == TINYFISH_SEARCH_URL
    assert kwargs["params"] == {"query": "what is rag", "location": "US"}
    assert kwargs["headers"]["X-API-Key"] == "tf-test"
    assert kwargs["headers"]["X-TF-Client-Name"] == "rankify"
    assert kwargs["allow_redirects"] is False
    assert "tf-test" not in str(kwargs["params"])
    assert result.error is None
    assert result.data["organic"] == [
        {"title": "RAG explained", "link": "https://example.com/rag", "snippet": "Retrieval-augmented generation",
         "date": "2026-11-01"},
        {"title": "", "link": "https://example.org/b", "snippet": ""},
    ]


def test_explicit_key_wins_and_location_other_than_a_country_code_is_dropped(monkeypatch):
    monkeypatch.setenv("TINYFISH_API_KEY", "from-env")
    client = TinyFishApiClient(api_key="explicit")
    with mock.patch("requests.get", return_value=_response(SAMPLE)) as get:
        client.search_web("q", search_location="United States")
        client.search_web("q", search_location="1!")
    assert get.call_args.kwargs["headers"]["X-API-Key"] == "explicit"
    assert all("location" not in call.kwargs["params"] for call in get.call_args_list)


def test_results_are_capped_at_num_results_and_one_page():
    client = TinyFishApiClient(api_key="k")
    rows = [{"title": f"T{i}", "url": f"https://e.example/{i}", "snippet": ""} for i in range(10)]
    with mock.patch("requests.get", return_value=_response({"results": rows})):
        assert len(client.search_web("q", num_results=3).data["organic"]) == 3
        assert len(client.search_web("q", num_results=50).data["organic"]) == 10
        assert len(client.search_web("q", num_results=0).data["organic"]) == 1
        assert len(client.search_web("q", num_results=None).data["organic"]) == 10


def test_long_query_is_cut_to_the_api_limit():
    client = TinyFishApiClient(api_key="k")
    with mock.patch("requests.get", return_value=_response({"results": []})) as get:
        client.search_web("x" * 2500)
    assert len(get.call_args.kwargs["params"]["query"]) == 2000


def test_blank_query_makes_no_request():
    client = TinyFishApiClient(api_key="k")
    with mock.patch("requests.get") as get:
        result = client.search_web("   ")
        assert client.search_web(None).error == "query is required"
    assert result.error == "query is required"
    get.assert_not_called()


def test_http_error_reports_status_without_url_or_key():
    client = TinyFishApiClient(api_key="secret-key")
    with mock.patch("requests.get", return_value=_response({"error": "bad key"}, status=401)):
        result = client.search_web("private query")
    assert result.error == "TinyFish API request failed (HTTP 401)"
    assert "secret-key" not in result.error and "private" not in result.error


def test_redirect_is_refused():
    client = TinyFishApiClient(api_key="k")
    with mock.patch("requests.get", return_value=_response({}, status=302)):
        result = client.search_web("q")
    assert "redirect" in result.error


def test_network_error_names_only_the_error_type():
    client = TinyFishApiClient(api_key="k")
    with mock.patch("requests.get", side_effect=requests.ConnectionError("https://api.search.tinyfish.ai/?query=secret")):
        result = client.search_web("secret")
    assert result.error == "TinyFish API request failed: ConnectionError"


def test_unexpected_body_is_an_error_not_an_empty_search():
    client = TinyFishApiClient(api_key="k")
    with mock.patch("requests.get", return_value=_response({"detail": "proxy page"})):
        assert client.search_web("q").error == "TinyFish API returned an unexpected response"
    with mock.patch("requests.get", return_value=_response({"results": []})):
        result = client.search_web("q")
    assert result.error is None and result.data["organic"] == []


def test_factory_selects_tinyfish_with_the_passed_key():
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

        tool = WebSearchTool(search_provider="TinyFish", search_provider_api_key="tf-key")
        tool.setup()
        assert isinstance(tool.search_client, TinyFishApiClient)
        assert tool.search_client.header["X-API-Key"] == "tf-key"
