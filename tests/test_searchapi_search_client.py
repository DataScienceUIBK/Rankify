"""Offline tests for the SearchApi web search client."""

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

from rankify.tools.websearch.serp.SearchApiIoClient import (  # noqa: E402
    SEARCHAPI_SEARCH_URL,
    SearchApiIoClient,
)

GOTO = "https://www.google.com/goto?url=CAESabc"


def _response(payload, status=200):
    resp = mock.Mock()
    resp.status_code = status
    resp.is_redirect = 300 <= status < 400
    resp.json.return_value = payload
    if status >= 400:
        resp.raise_for_status.side_effect = requests.HTTPError(f"{status} for url: {SEARCHAPI_SEARCH_URL}?q=q",
                                                               response=resp)
    else:
        resp.raise_for_status.return_value = None
    return resp


def _search(payload, status=200, **kwargs):
    client = SearchApiIoClient(api_key="k")
    with mock.patch("requests.get", return_value=_response(payload, status)):
        return client.search_web("q", **kwargs)


SAMPLE = {
    "organic_results": [
        {"position": 1, "title": "RAG explained", "link": "https://example.com/rag", "domain": "example.com",
         "snippet": "Retrieval-augmented generation", "date": "Sep 8, 2023"},
        {"position": 2, "title": "No link", "snippet": "dropped"},
        {"position": 3, "title": None, "link": " https://example.org/b ", "snippet": None},
        {"position": 4, "title": 7, "link": 7, "snippet": "dropped"},
        {"position": 5, "title": "Script", "link": "javascript:alert(1)", "snippet": "dropped"},
        "not a row",
    ],
}


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("SEARCHAPI_API_KEY", raising=False)
    monkeypatch.delenv("SEARCHAPI_RESOLVE_LINKS", raising=False)


def test_requires_a_key():
    with pytest.raises(ValueError, match="SEARCHAPI_API_KEY"):
        SearchApiIoClient()
    with pytest.raises(ValueError, match="SEARCHAPI_API_KEY"):
        SearchApiIoClient(api_key="   ")


@pytest.mark.parametrize("key", ["secret\nkey", "secret key", "secret-ké"])
def test_key_that_cannot_be_a_header_is_rejected_without_repeating_it(key):
    with pytest.raises(ValueError) as error:
        SearchApiIoClient(api_key=key)
    assert "secret" not in str(error.value)


def test_request_shape_and_mapping(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "sa-test")
    client = SearchApiIoClient()
    with mock.patch("requests.get", return_value=_response(SAMPLE)) as get:
        result = client.search_web("  what is rag  ", num_results=5, search_location="US")
    kwargs = get.call_args.kwargs
    assert kwargs["url"] == SEARCHAPI_SEARCH_URL
    assert kwargs["params"] == {"engine": "google", "q": "what is rag", "gl": "us"}
    assert kwargs["headers"]["Authorization"] == "Bearer sa-test"
    assert kwargs["allow_redirects"] is False
    assert result.error is None
    assert result.data["organic"] == [
        {"title": "RAG explained", "link": "https://example.com/rag", "snippet": "Retrieval-augmented generation",
         "date": "Sep 8, 2023"},
        {"title": "", "link": "https://example.org/b", "snippet": ""},
    ]


def test_explicit_key_wins_and_location_other_than_a_country_code_is_dropped(monkeypatch):
    monkeypatch.setenv("SEARCHAPI_API_KEY", "from-env")
    client = SearchApiIoClient(api_key="explicit")
    with mock.patch("requests.get", return_value=_response(SAMPLE)) as get:
        client.search_web("q", search_location="United States")
        client.search_web("q", search_location="1!")
    assert get.call_args.kwargs["headers"]["Authorization"] == "Bearer explicit"
    assert all("gl" not in call.kwargs["params"] for call in get.call_args_list)


REDIRECTS = {"organic_results": [
    {"title": "Direct", "link": "https://example.com/a", "domain": "example.com"},
    {"title": "Guide", "link": GOTO + "1", "domain": "one.example", "link_token": "t1"},
    {"title": "Paper", "link": GOTO + "2", "domain": "two.example", "link_token": "t2"},
    {"title": "No domain", "link": GOTO + "3", "link_token": "t3"},
]}


def _resolve(*answers, payload=REDIRECTS, num_results=10, **client_kwargs):
    """Search, then answer each Resolve request with the next item of `answers`."""
    client = SearchApiIoClient(api_key="k", **client_kwargs)
    with mock.patch("requests.get", return_value=_response(payload)), \
            mock.patch("requests.post", side_effect=list(answers)) as post, \
            mock.patch("time.sleep") as sleep:
        result = client.search_web("q", num_results=num_results)
    assert result.is_success
    return result.data["organic"], post, sleep


def test_redirects_are_resolved_in_one_request():
    organic, post, _ = _resolve(_response({"results": [
        {"id": "2", "link": "https://three.example/c"},
        {"id": "0", "link": "https://one.example/a"},
        {"id": "1", "link": "https://two.example/b"},
    ]}))
    assert [(row["title"], row["link"]) for row in organic] == [
        ("Direct", "https://example.com/a"), ("Guide", "https://one.example/a"),
        ("Paper", "https://two.example/b"), ("No domain", "https://three.example/c")]
    kwargs = post.call_args.kwargs
    assert post.call_count == 1
    assert kwargs["params"] == {"engine": "google_resolve"}
    assert kwargs["json"] == {"results": [{"id": "0", "link_token": "t1"}, {"id": "1", "link_token": "t2"},
                                          {"id": "2", "link_token": "t3"}]}
    assert kwargs["headers"]["Authorization"] == "Bearer k" and kwargs["allow_redirects"] is False


def test_only_links_that_are_not_ready_are_sent_again():
    organic, post, sleep = _resolve(
        _response({"retry_after": 7, "results": [
            {"id": "0", "link": "https://one.example/a"},
            {"id": "1", "link": GOTO + "2", "link_token": "t2"},
            {"id": "2", "link": GOTO + "3", "link_token": "t3", "error": "no destination"},
        ]}),
        _response({"results": [{"id": "0", "link": "https://two.example/b"}]}))
    assert [row["link"] for row in organic[1:]] == ["https://one.example/a", "https://two.example/b", GOTO + "3"]
    assert post.call_args.kwargs["json"] == {"results": [{"id": "0", "link_token": "t2"}]}
    sleep.assert_called_once_with(7)


def test_resolving_stops_after_two_rounds_without_progress():
    not_ready = _response({"retry_after": 0, "results": [
        {"id": str(i), "link": GOTO, "link_token": f"t{i + 1}"} for i in range(3)]})
    organic, post, _ = _resolve(not_ready, not_ready, not_ready)
    assert post.call_count == 2
    assert [row["title"] for row in organic] == ["Direct", "Guide (one.example)", "Paper (two.example)", "No domain"]


def test_resolving_does_not_wait_past_its_time_budget():
    _, post, sleep = _resolve(_response({"retry_after": 600, "results": [
        {"id": str(i), "link": GOTO, "link_token": f"t{i + 1}"} for i in range(3)]}))
    assert post.call_count == 1
    sleep.assert_not_called()


@pytest.mark.parametrize("answer", [
    requests.Timeout("slow"),
    _response({"error": "nope"}, status=500),
    _response({}, status=302),
    _response(["not", "an", "object"]),
    _response({"results": None}),
    _response({"results": ["not a row"]}),
    _response({"results": [{"id": str(i), "link": "javascript:alert(1)"} for i in range(3)]}),
    _response({"results": [{"id": str(i), "link": GOTO} for i in range(3)]}),
])
def test_failed_resolving_keeps_the_search_and_names_the_site(answer):
    organic, _, _ = _resolve(answer)
    assert [row["title"] for row in organic] == ["Direct", "Guide (one.example)", "Paper (two.example)", "No domain"]
    assert [row["link"] for row in organic[1:]] == [GOTO + "1", GOTO + "2", GOTO + "3"]


def test_no_resolve_request_without_redirects_in_the_returned_rows():
    assert _resolve(num_results=1)[1].call_count == 0
    assert _resolve(payload=SAMPLE)[1].call_count == 0


def test_resolving_can_be_turned_off(monkeypatch):
    assert _resolve(resolve_links=False)[1].call_count == 0
    monkeypatch.setenv("SEARCHAPI_RESOLVE_LINKS", "0")
    assert _resolve()[1].call_count == 0


def test_results_are_capped_at_num_results_and_one_page():
    payload = {"organic_results": [{"title": f"T{i}", "link": f"https://e.example/{i}"} for i in range(12)]}
    for asked, expected in ((3, 3), (50, 10), (0, 1), (None, 10)):
        assert len(_search(payload, num_results=asked).data["organic"]) == expected


def test_blank_query_makes_no_request():
    client = SearchApiIoClient(api_key="k")
    with mock.patch("requests.get") as get:
        assert client.search_web("   ").error == "query is required"
        assert client.search_web(None).error == "query is required"
    get.assert_not_called()


def test_no_matches_is_an_empty_search_not_an_error():
    result = _search({"error": "Google didn't return any results."})
    assert result.error is None and result.data["organic"] == []
    assert _search({"organic_results": []}).data["organic"] == []


@pytest.mark.parametrize("payload", [
    {"error": "Something else went wrong"},
    {"error": "Something else went wrong", "organic_results": [{"title": "T", "link": "https://e.example"}]},
    {"search_metadata": {"status": "Success"}},
    {"organic_results": "oops"},
    {"organic_results": [{"title": "No link"}, "not a row"]},
    ["not", "an", "object"],
    None,
])
def test_unexpected_body_is_an_error_not_an_empty_search(payload):
    result = _search(payload)
    assert not result.is_success and result.data is None
    assert "Something else" not in result.error


def test_body_that_is_not_json_is_an_error():
    client = SearchApiIoClient(api_key="k")
    response = _response(None)
    response.json.side_effect = requests.exceptions.JSONDecodeError("bad", "<html>", 0)
    with mock.patch("requests.get", return_value=response):
        assert not client.search_web("q").is_success


def test_http_error_reports_status_without_url_or_key():
    client = SearchApiIoClient(api_key="secret-key")
    with mock.patch("requests.get", return_value=_response({"error": "Invalid API key."}, status=401)):
        result = client.search_web("private query")
    assert result.error == "SearchApi request failed (HTTP 401)"


def test_redirect_is_refused():
    assert "redirect" in _search({}, status=302).error


def test_network_error_names_only_the_error_type():
    client = SearchApiIoClient(api_key="k")
    with mock.patch("requests.get", side_effect=requests.ConnectionError(f"{SEARCHAPI_SEARCH_URL}?q=secret")):
        result = client.search_web("secret")
    assert result.error == "SearchApi request failed: ConnectionError"


def test_factory_selects_searchapi_with_the_passed_key():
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

        tool = WebSearchTool(search_provider="SearchApi", search_provider_api_key="sa-key")
        tool.setup()
        assert isinstance(tool.search_client, SearchApiIoClient)
        assert tool.search_client.header["Authorization"] == "Bearer sa-key"
