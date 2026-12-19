import json
import re
import time
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

import requests

from rankify.tools.websearch.models.SerpResults import SerpResult
from rankify.tools.websearch.serp.SearchAPIClient import SearchAPIClient

PARALLEL_MCP_URL = "https://mcp.parallel.ai/mcp"
PARALLEL_USER_AGENT = "Rankify"
PARALLEL_PROTOCOL_VERSION = "2025-06-18"
PARALLEL_MAX_BYTES = 4_000_000
PARALLEL_SNIPPET_CHARS = 1500

_SITE_RE = re.compile(r"(?<!\S)site:(\S*)", re.IGNORECASE)
_DOMAIN_RE = re.compile(r"^[a-z0-9-]+(\.[a-z0-9-]+)+$")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "how", "i", "in",
    "is", "it", "of", "on", "or", "that", "the", "this", "to", "was", "what", "when", "where", "which",
    "who", "why", "with",
}


class ParallelMcpError(Exception):
    pass


def _bare_domain(value: str) -> Optional[str]:
    value = value.strip().lower()
    if "://" in value:
        value = value.split("://", 1)[1]
    value = re.split(r"[/?#:]", value, maxsplit=1)[0].strip(".")
    return value if _DOMAIN_RE.match(value) else None


def build_search_request(query: str) -> Optional[Tuple[str, List[str], List[str]]]:
    """
    Turn a user query into Parallel ``web_search`` arguments.

    Returns ``(objective, search_queries, domains)`` or ``None`` for blank or punctuation-only input.
    ``site:`` filters are reduced to bare domains, because the tool rejects URL paths, and are also
    enforced locally on the results.
    """
    query = query or ""
    domains: List[str] = []
    for token in _SITE_RE.findall(query):
        domain = _bare_domain(token)
        if domain and domain not in domains:
            domains.append(domain)
    text = " ".join(_SITE_RE.sub(" ", query).split())
    words = [w.strip("\"'`()[]{}<>,;:!?") for w in text.split()]
    words = [w for w in words if any(ch.isalnum() for ch in w)]
    if not words and not domains:
        return None

    site = [f"site:{domains[0]}"] if len(domains) == 1 else []
    budget = 6 - len(site)
    if not words:
        objective = f"Find pages on {' or '.join(domains)}."
        queries = [" ".join(site + ["home", "page", "overview"])] if site else [f"{d} home page" for d in domains[:3]]
        return objective, queries, domains

    if len(words) < 3:
        topic = " ".join(words)
        objective = f"Find general information about {topic}."
        queries = [" ".join(site + words + ["background", "and", "overview"]), " ".join(site + ["what", "is"] + words)]
    else:
        objective = text
        content = [w for w in words if w.lower() not in _STOPWORDS]
        if len(content) < 3:
            content = words
        queries = []
        if len(words) <= budget:
            queries.append(" ".join(site + words))
        for window in (content[:budget], content[-budget:]):
            if len(window) >= 3:
                queries.append(" ".join(site + window))
    if domains:
        objective += f" Only use results from {' or '.join(domains)}."
    distinct: List[str] = []
    for q in queries:
        if q.lower() not in (d.lower() for d in distinct):
            distinct.append(q)
    return objective, distinct[:3], domains


def _host_allowed(url: str, domains: List[str]) -> bool:
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    return not domains or any(host == d or host.endswith("." + d) for d in domains)


class ParallelMcpClient(SearchAPIClient):
    """
    Search API client for Parallel's free, keyless MCP server (https://mcp.parallel.ai/mcp).

    No API key is needed or sent. Each search opens a short MCP session over Streamable HTTP,
    calls the ``web_search`` tool once and closes the session. Anonymous use is rate-limited.

    Results are returned in the same ``organic`` shape as ``SerperApiClient`` (title, link,
    snippet, date), so ``build_search_context`` and ``OnlineRetriever`` work unchanged.
    """

    def __init__(self, timeout: float = 30, max_bytes: int = PARALLEL_MAX_BYTES):
        self.url = PARALLEL_MCP_URL
        self.timeout = timeout
        self.max_bytes = max_bytes

    def search_web(self, query: str, num_results: int = 10, search_location: Optional[str] = None) -> SerpResult[
        Dict[str, Any]]:
        # Parallel's web_search has no country parameter, so `search_location` is accepted and ignored.
        request = build_search_request(query)
        if request is None:
            return SerpResult(error="query is required")
        objective, search_queries, domains = request
        try:
            items = self._search(objective, search_queries)
        except ParallelMcpError as e:
            return SerpResult(error=f"Parallel MCP search failed: {e}")
        except requests.RequestException as e:
            return SerpResult(error=f"Parallel MCP request failed {str(e)}")
        except Exception as e:
            return SerpResult(error=f"Unexpected error {str(e)}")
        organic = self.to_organic(items, domains)[:max(1, int(num_results))]
        return SerpResult(data={
            'organic': organic,
            'topStories': [],
            'images': [],
            'answerBox': None,
            'peopleAlsoAsk': None,
            'relatedSearches': None,
        })

    @staticmethod
    def to_organic(items: List[Dict[str, Any]], domains: Optional[List[str]] = None) -> List[Dict[str, Any]]:
        organic, seen = [], set()
        for item in items:
            url = item.get('url') or ""
            if not url or url in seen or not _host_allowed(url, domains or []):
                continue
            seen.add(url)
            snippet = " ".join(e.strip() for e in item.get('excerpts') or [] if isinstance(e, str))
            title = " ".join((item.get('title') or "").split())
            entry = {'title': title, 'link': url, 'snippet': snippet[:PARALLEL_SNIPPET_CHARS]}
            if item.get('publish_date'):
                entry['date'] = item['publish_date']
            organic.append(entry)
        return organic

    def _search(self, objective: str, search_queries: List[str]) -> List[Dict[str, Any]]:
        deadline = time.monotonic() + self.timeout
        session = requests.Session()
        state = {'session_id': None, 'protocol': PARALLEL_PROTOCOL_VERSION}
        try:
            init = self._rpc(session, state, deadline, 1, "initialize", {
                "protocolVersion": PARALLEL_PROTOCOL_VERSION,
                "capabilities": {},
                "clientInfo": {"name": "rankify", "version": "0"},
            })
            state['protocol'] = init.get("protocolVersion") or PARALLEL_PROTOCOL_VERSION
            self._notify(session, state, deadline, "notifications/initialized")
            result = self._rpc(session, state, deadline, 2, "tools/call", {
                "name": "web_search",
                "arguments": {"objective": objective, "search_queries": search_queries},
            })
            text = " ".join(c.get("text", "") for c in result.get("content") or [] if c.get("type") == "text")
            if result.get("isError"):
                raise ParallelMcpError(f"web_search returned an error: {text[:300]}")
            data = result.get("structuredContent")
            if not isinstance(data, dict):
                try:
                    data = json.loads(text)
                except ValueError:
                    raise ParallelMcpError("web_search returned malformed content")
            results = data.get("results") if isinstance(data, dict) else None
            return results if isinstance(results, list) else []
        finally:
            if state['session_id']:
                try:
                    session.delete(self.url, headers=self._headers(state), timeout=5, allow_redirects=False).close()
                except requests.RequestException:
                    pass
            session.close()

    def _headers(self, state: Dict[str, Any], content: bool = False) -> Dict[str, str]:
        headers = {"User-Agent": PARALLEL_USER_AGENT}
        if content:
            headers["Content-Type"] = "application/json"
            headers["Accept"] = "application/json, text/event-stream"
        if state['session_id']:
            headers["Mcp-Session-Id"] = state['session_id']
            headers["MCP-Protocol-Version"] = state['protocol']
        return headers

    def _post(self, session: requests.Session, state: Dict[str, Any], deadline: float, body: Dict[str, Any]):
        for attempt in range(2):
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise ParallelMcpError("timed out")
            response = session.post(self.url, data=json.dumps(body).encode("utf-8"),
                                    headers=self._headers(state, content=True), stream=True,
                                    timeout=(min(10.0, remaining), remaining), allow_redirects=False)
            if response.status_code == 429:
                retry_after = response.headers.get("Retry-After", "")
                response.close()
                wait = int(retry_after) if retry_after.isdigit() else None
                if attempt == 0 and wait is not None and wait <= 5 and wait < deadline - time.monotonic() - 1:
                    time.sleep(wait)
                    continue
                raise ParallelMcpError(f"rate limited (HTTP 429, Retry-After: {retry_after or 'unset'})")
            if 300 <= response.status_code < 400:
                response.close()
                raise ParallelMcpError(f"refused redirect (HTTP {response.status_code})")
            if response.status_code >= 400:
                response.close()
                raise ParallelMcpError(f"HTTP {response.status_code}")
            return response
        raise ParallelMcpError("rate limited (HTTP 429)")

    def _notify(self, session: requests.Session, state: Dict[str, Any], deadline: float, method: str) -> None:
        self._post(session, state, deadline, {"jsonrpc": "2.0", "method": method}).close()

    def _rpc(self, session: requests.Session, state: Dict[str, Any], deadline: float, rpc_id: int, method: str,
             params: Dict[str, Any]) -> Dict[str, Any]:
        response = self._post(session, state, deadline,
                              {"jsonrpc": "2.0", "id": rpc_id, "method": method, "params": params})
        try:
            if method == "initialize":
                state['session_id'] = response.headers.get("Mcp-Session-Id") or None
            content_type = response.headers.get("Content-Type", "").lower()
            if "text/event-stream" in content_type:
                message = self._read_sse(response, rpc_id, deadline)
            elif "application/json" in content_type:
                message = self._match(json.loads(self._read_all(response, deadline).decode("utf-8")), rpc_id)
            else:
                raise ParallelMcpError(f"unexpected content type {content_type or 'none'}")
        except ValueError:
            raise ParallelMcpError(f"malformed {method} response")
        finally:
            response.close()
        if message is None:
            raise ParallelMcpError(f"no {method} response")
        if "error" in message:
            error = message["error"] or {}
            raise ParallelMcpError(f"{method} error {error.get('code')}: {str(error.get('message'))[:300]}")
        result = message.get("result")
        if not isinstance(result, dict):
            raise ParallelMcpError(f"malformed {method} response")
        return result

    @staticmethod
    def _match(payload: Any, rpc_id: int) -> Optional[Dict[str, Any]]:
        for message in payload if isinstance(payload, list) else [payload]:
            if not isinstance(message, dict) or message.get("id") != rpc_id:
                continue
            if "result" in message or "error" in message:
                return message
        return None

    def _chunks(self, response: requests.Response, deadline: float):
        # read1 returns whatever bytes are available, so a stream the server keeps open after
        # the matching response does not block until EOF.
        read1 = getattr(response.raw, "read1", None)
        total = 0
        while True:
            if time.monotonic() > deadline:
                raise ParallelMcpError("timed out")
            chunk = read1(65536, decode_content=True) if read1 else response.raw.read(1, decode_content=True)
            if not chunk:
                return
            total += len(chunk)
            if total > self.max_bytes:
                raise ParallelMcpError("response too large")
            yield chunk

    def _read_all(self, response: requests.Response, deadline: float) -> bytes:
        return b"".join(self._chunks(response, deadline))

    def _read_sse(self, response: requests.Response, rpc_id: int, deadline: float) -> Optional[Dict[str, Any]]:
        buffer, data_lines = b"", []
        for chunk in self._chunks(response, deadline):
            buffer += chunk
            while b"\n" in buffer:
                line, buffer = buffer.split(b"\n", 1)
                line = line.rstrip(b"\r")
                if line:
                    if line.startswith(b"data:"):
                        value = line[5:]
                        data_lines.append(value[1:] if value.startswith(b" ") else value)
                    continue
                if data_lines:
                    message = self._match(json.loads(b"\n".join(data_lines).decode("utf-8")), rpc_id)
                    data_lines = []
                    if message is not None:
                        return message
        return None
