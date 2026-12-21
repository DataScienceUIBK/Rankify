"""Offline tests for the Parallel MCP web search client, using a local HTTP receiver."""

import json
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import pytest

# Register bare package stubs so the client loads without running `rankify/__init__.py`,
# which imports the full pipeline and its ML dependencies.
ROOT = Path(__file__).resolve().parents[1]
for name in ("rankify", "rankify.tools", "rankify.tools.websearch", "rankify.tools.websearch.serp",
             "rankify.tools.websearch.models", "rankify.tools.websearch.context"):
    if name not in sys.modules:
        pkg = types.ModuleType(name)
        pkg.__path__ = [str(ROOT.joinpath(*name.split(".")))]
        sys.modules[name] = pkg

from rankify.tools.websearch.serp.ParallelMcpClient import (  # noqa: E402
    PARALLEL_MCP_URL,
    PARALLEL_USER_AGENT,
    ParallelMcpClient,
    build_search_request,
)

RESULTS = {"search_id": "s1", "results": [
    {"url": "https://en.wikipedia.org/wiki/Okapi_BM25", "title": "Okapi BM25", "publish_date": "2024-01-02",
     "excerpts": ["BM25 is a ranking function.", "Used by search engines."]},
    {"url": "https://example.com/bm25", "title": "\n\tBM25 notes\n", "excerpts": None},
    {"url": "https://en.wikipedia.org/wiki/Okapi_BM25", "title": "dup", "excerpts": []},
    {"url": "ftp://example.com/x", "title": "not http", "excerpts": []},
]}


def _sse(message):
    return f"event: message\ndata: {json.dumps(message)}\n\n".encode()


class Receiver:
    def __init__(self):
        self.requests = []
        self.release = threading.Event()
        self.mode = {}
        receiver = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _record(self, body):
                receiver.requests.append({"method": self.command, "headers": dict(self.headers), "body": body})

            def do_DELETE(self):
                self._record(None)
                self.send_response(200)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                self._record(body)
                receiver.respond(self, body)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}/mcp"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def respond(self, h, body):
        method = body.get("method")
        mode = self.mode
        if method == "notifications/initialized":
            h.send_response(202)
            h.send_header("Content-Length", "0")
            h.end_headers()
            return
        if method == "initialize":
            if mode.get("init_429") and not getattr(self, "_retried", False):
                self._retried = True
                h.send_response(429)
                h.send_header("Retry-After", mode["init_429"])
                h.send_header("Content-Length", "0")
                h.end_headers()
                return
            if mode.get("redirect"):
                h.send_response(307)
                h.send_header("Location", "https://evil.example/mcp")
                h.send_header("Content-Length", "0")
                h.end_headers()
                return
            msg = {"jsonrpc": "2.0", "id": body["id"], "result": {"protocolVersion": "2025-06-18"}}
            if mode.get("json"):
                payload = json.dumps(msg).encode()
                h.send_response(200)
                h.send_header("Content-Type", "application/json")
                h.send_header("Content-Length", str(len(payload)))
                h.end_headers()
                h.wfile.write(payload)
                return
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Mcp-Session-Id", "sess-1")
            h.send_header("Connection", "close")
            h.end_headers()
            h.wfile.write(_sse(msg))
            h.wfile.flush()
            return
        # tools/call
        if mode.get("stall"):
            h.send_response(200)
            h.send_header("Content-Type", "text/event-stream")
            h.send_header("Connection", "close")
            h.end_headers()
            h.wfile.flush()
            self.release.wait(10)
            return
        if "rpc_error" in mode:
            msg = {"jsonrpc": "2.0", "id": body["id"], "error": {"code": -32602, "message": "bad args"}}
        elif "is_error" in mode:
            msg = {"jsonrpc": "2.0", "id": body["id"],
                   "result": {"isError": True, "content": [{"type": "text", "text": "too many requests"}]}}
        else:
            text = json.dumps(mode.get("results", RESULTS))
            msg = {"jsonrpc": "2.0", "id": body["id"], "result": {"content": [{"type": "text", "text": text}]}}
        if mode.get("json"):
            payload = json.dumps(msg).encode()
            h.send_response(200)
            h.send_header("Content-Type", "application/json")
            h.send_header("Content-Length", str(len(payload)))
            h.end_headers()
            h.wfile.write(payload)
            return
        h.send_response(200)
        h.send_header("Content-Type", "text/event-stream")
        h.send_header("Connection", "close")
        h.end_headers()
        # A server notification first, then the response split across writes, then keep the stream open.
        h.wfile.write(_sse({"jsonrpc": "2.0", "method": "notifications/progress", "params": {}}))
        h.wfile.flush()
        if mode.get("malformed"):
            h.wfile.write(b"data: {not json\n\n")
        else:
            event = _sse(msg) if not mode.get("huge") else b"data: " + b"x" * 300_000 + b"\n\n"
            for part in (event[:20], event[20:]):
                h.wfile.write(part)
                h.wfile.flush()
                time.sleep(0.05)
        self.release.wait(10)

    def close(self):
        self.release.set()
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def receiver(monkeypatch):
    for var in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
        monkeypatch.delenv(var, raising=False)
    r = Receiver()
    yield r
    r.close()


def _client(receiver, **kwargs):
    client = ParallelMcpClient(**kwargs)
    client.url = receiver.url
    return client


def _assert_headers(requests_seen):
    for req in requests_seen:
        headers = {k.lower(): v for k, v in req["headers"].items()}
        assert headers["user-agent"] == PARALLEL_USER_AGENT
        assert "authorization" not in headers and "x-api-key" not in headers


def test_default_url_is_parallel_mcp():
    assert ParallelMcpClient().url == "https://mcp.parallel.ai/mcp" == PARALLEL_MCP_URL


def test_sse_session_flow_returns_before_stream_closes(receiver):
    start = time.monotonic()
    result = _client(receiver).search_web("what is the bm25 ranking function", num_results=5)
    assert time.monotonic() - start < 5
    assert result.is_success, result.error
    assert result.data["organic"] == [
        {"title": "Okapi BM25", "link": "https://en.wikipedia.org/wiki/Okapi_BM25",
         "snippet": "BM25 is a ranking function. Used by search engines.", "date": "2024-01-02"},
        {"title": "BM25 notes", "link": "https://example.com/bm25", "snippet": ""},
    ]
    seen = receiver.requests
    assert [r["method"] for r in seen] == ["POST", "POST", "POST", "DELETE"]
    assert [r["body"]["method"] for r in seen[:3]] == ["initialize", "notifications/initialized", "tools/call"]
    args = seen[2]["body"]["params"]["arguments"]
    assert seen[2]["body"]["params"]["name"] == "web_search"
    assert set(args) == {"objective", "search_queries"}
    for req in seen[1:]:
        assert req["headers"]["Mcp-Session-Id"] == "sess-1"
        assert req["headers"]["MCP-Protocol-Version"] == "2025-06-18"
    _assert_headers(seen)


def test_json_mode_without_session_sends_no_delete(receiver):
    receiver.mode = {"json": True}
    result = _client(receiver).search_web("bm25", num_results=1)
    assert result.is_success and len(result.data["organic"]) == 1
    assert [r["method"] for r in receiver.requests] == ["POST", "POST", "POST"]
    _assert_headers(receiver.requests)


@pytest.mark.parametrize("mode, message", [
    ({"rpc_error": True}, "tools/call error -32602"),
    ({"is_error": True}, "web_search returned an error"),
    ({"malformed": True}, "malformed tools/call response"),
    ({"huge": True}, "response too large"),
])
def test_errors_still_close_session(receiver, mode, message):
    receiver.mode = mode
    result = _client(receiver, max_bytes=100_000).search_web("bm25 ranking")
    assert not result.is_success and message in result.error
    assert receiver.requests[-1]["method"] == "DELETE"
    _assert_headers(receiver.requests)


def test_timeout_is_bounded_and_cleans_up(receiver):
    receiver.mode = {"stall": True}
    start = time.monotonic()
    result = _client(receiver, timeout=1.5).search_web("bm25 ranking")
    assert time.monotonic() - start < 4
    assert not result.is_success
    assert receiver.requests[-1]["method"] == "DELETE"
    _assert_headers(receiver.requests)


def test_rate_limit_retry_after_short_wait(receiver):
    receiver.mode = {"init_429": "0"}
    result = _client(receiver).search_web("bm25 ranking")
    assert result.is_success
    assert [r["body"]["method"] for r in receiver.requests[:2]] == ["initialize", "initialize"]
    _assert_headers(receiver.requests)


def test_rate_limit_long_retry_after_is_reported(receiver):
    receiver.mode = {"init_429": "120"}
    start = time.monotonic()
    result = _client(receiver).search_web("bm25 ranking")
    assert time.monotonic() - start < 2
    assert not result.is_success and "Retry-After: 120" in result.error
    assert len(receiver.requests) == 1
    _assert_headers(receiver.requests)


def test_redirect_is_refused(receiver):
    receiver.mode = {"redirect": True}
    result = _client(receiver).search_web("bm25 ranking")
    assert not result.is_success and "redirect" in result.error
    assert len(receiver.requests) == 1


def test_cancellation_still_deletes_session(receiver):
    client = _client(receiver)
    original = client._rpc

    def cancel_on_call(session, state, deadline, rpc_id, method, params):
        if method == "tools/call":
            raise KeyboardInterrupt
        return original(session, state, deadline, rpc_id, method, params)

    client._rpc = cancel_on_call
    with pytest.raises(KeyboardInterrupt):
        client.search_web("bm25 ranking")
    assert receiver.requests[-1]["method"] == "DELETE"
    _assert_headers(receiver.requests)


def test_proxy_failure_is_reported(receiver, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    result = _client(receiver).search_web("bm25 ranking")
    assert not result.is_success and "request failed" in result.error
    assert receiver.requests == []


def test_site_filter_is_enforced_locally(receiver):
    result = _client(receiver).search_web("site:wikipedia.org bm25", num_results=10)
    assert [r["link"] for r in result.data["organic"]] == ["https://en.wikipedia.org/wiki/Okapi_BM25"]


@pytest.mark.parametrize("query", ["", "   ", "?!...", "site:", "site:/// ???"])
def test_blank_or_punctuation_sends_nothing(query):
    with mock.patch("requests.Session.post") as post:
        result = ParallelMcpClient().search_web(query)
    assert not result.is_success and result.error == "query is required"
    post.assert_not_called()


def _check_queries(queries):
    assert 1 <= len(queries) <= 3 and len({q.lower() for q in queries}) == len(queries)
    for q in queries:
        assert 3 <= len(q.split()) <= 6, q
        for banned in ("news", "latest", "2025", "2026", "recent", '"'):
            assert banned not in q.lower()


def test_query_shaping():
    objective, queries, domains = build_search_request("transformers")
    assert objective == "Find general information about transformers."
    assert queries == ["transformers background and overview", "what is transformers"] and domains == []

    objective, queries, _ = build_search_request("dense retrieval")
    assert objective == "Find general information about dense retrieval."
    _check_queries(queries)

    objective, queries, domains = build_search_request("site:https://docs.python.org/3/library/")
    assert domains == ["docs.python.org"] and queries == ["site:docs.python.org home page overview"]

    objective, queries, _ = build_search_request("Who proposed the BM25 ranking function?")
    assert objective == "Who proposed the BM25 ranking function?"
    _check_queries(queries)

    long_query = ("site:arxiv.org/abs how do learned sparse retrieval models like SPLADE compare with "
                  "dense retrievers on BEIR zero-shot benchmarks")
    objective, queries, domains = build_search_request(long_query)
    assert domains == ["arxiv.org"] and objective.endswith("Only use results from arxiv.org.")
    assert "site:arxiv.org/abs" not in objective
    _check_queries(queries)
    assert all(q.startswith("site:arxiv.org ") for q in queries)
    for objective, queries, _ in [build_search_request(q) for q in ("transformers", "dense retrieval")]:
        _check_queries(queries)


def test_factory_selects_parallel_and_keeps_serper_default(monkeypatch):
    for var in ("SERPER_API_KEY", "SERPER_API_URL", "KEENABLE_API_KEY", "KEENABLE_KEYLESS"):
        monkeypatch.delenv(var, raising=False)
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
        from rankify.tools.websearch.serp.SerperApiClient import SerperApiClient

        tool = WebSearchTool(search_provider="parallel", search_provider_api_key="serper-key")
        tool.setup()
        assert isinstance(tool.search_client, ParallelMcpClient)
        assert WebSearchTool().search_provider == "serper"
        with mock.patch("requests.post") as post, mock.patch("requests.Session.post") as session_post:
            post.return_value.json.return_value = {"organic": []}
            post.return_value.raise_for_status.return_value = None
            client = WebSearchTool.create_search_api("serper", api_key="k")
            assert isinstance(client, SerperApiClient)
            client.search_web("bm25")
            assert "mcp.parallel.ai" not in post.call_args.kwargs["url"]
            session_post.assert_not_called()
