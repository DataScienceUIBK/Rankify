import os
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlsplit

import requests

from rankify.tools.websearch.models.SerpResults import SerpResult
from rankify.tools.websearch.serp.SearchAPIClient import SearchAPIClient

SEARCHAPI_SEARCH_URL = "https://www.searchapi.io/api/v1/search"
SEARCHAPI_PAGE_SIZE = 10
# Total seconds one search may spend turning Google redirect links into site links.
SEARCHAPI_RESOLVE_BUDGET = 60
# Google answers a search without matches with HTTP 200 and this text in `error`.
SEARCHAPI_NO_RESULTS = "didn't return any results"


class SearchApiIoClient(SearchAPIClient):
    """
    Search API client for SearchApi's Google engine (https://www.searchapi.io/docs/google).

    The ``Io`` in the name keeps it apart from ``SearchAPIClient``, the abstract base class.

    Reads the API key from ``api_key`` or the ``SEARCHAPI_API_KEY`` env var. One call returns one
    page of up to ten organic results, so ``num_results`` above ten is capped at that page.

    Results are returned in the same ``organic`` shape as ``SerperApiClient`` (title, link,
    snippet, date), so ``build_search_context`` and ``OnlineRetriever`` work unchanged.

    Google returns many links as ``google.com/goto`` redirects, which often show the scraper a
    waiting page instead of the site. With ``resolve_links`` (the default) they are swapped for the
    site's own link through https://www.searchapi.io/docs/google-resolve-api, which can add up to
    ``SEARCHAPI_RESOLVE_BUDGET`` seconds to a search. ``SEARCHAPI_RESOLVE_LINKS=0`` turns it off.
    """

    def __init__(self, api_key: Optional[str] = None, timeout: int = 30, resolve_links: Optional[bool] = None):
        self.api_key = (api_key or os.getenv("SEARCHAPI_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("SEARCHAPI_API_KEY is not set. Pass api_key or set SEARCHAPI_API_KEY.")
        # requests repeats an invalid header value in its error, so reject such a key here, unquoted.
        if not all("!" <= char <= "~" for char in self.api_key):
            raise ValueError("SEARCHAPI_API_KEY contains characters that are not allowed in an HTTP header.")
        self.timeout = timeout
        if resolve_links is None:
            resolve_links = os.getenv("SEARCHAPI_RESOLVE_LINKS", "1").strip().lower() not in ("0", "false", "no", "off")
        self.resolve_links = resolve_links
        self.api_url = SEARCHAPI_SEARCH_URL
        self.header = {
            "Accept": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def search_web(self, query: str, num_results: int = 10, search_location: Optional[str] = None) -> SerpResult[
        Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return SerpResult(error="query is required")
        params = {"engine": "google", "q": query.strip()}
        # Like Serper, `gl` takes a two-letter country code.
        location = search_location.strip() if isinstance(search_location, str) else ""
        if len(location) == 2 and location.isascii() and location.isalpha():
            params["gl"] = location.lower()
        try:
            limit = max(1, min(int(num_results), SEARCHAPI_PAGE_SIZE))
        except (TypeError, ValueError):
            limit = SEARCHAPI_PAGE_SIZE
        try:
            # Redirects are refused so the key header never reaches another host.
            response = requests.get(url=self.api_url, headers=self.header, params=params,
                                    timeout=self.timeout, allow_redirects=False)
            if response.is_redirect:
                return SerpResult(error=f"SearchApi request failed: unexpected redirect (HTTP {response.status_code})")
            response.raise_for_status()
            data = response.json()
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            return SerpResult(error=f"SearchApi request failed (HTTP {status})")
        except requests.RequestException as e:
            return SerpResult(error=f"SearchApi request failed: {type(e).__name__}")
        except ValueError:
            return SerpResult(error="SearchApi returned an unexpected response")

        if not isinstance(data, dict):
            return SerpResult(error="SearchApi returned an unexpected response")
        rows = data.get("organic_results")
        if data.get("error"):
            if SEARCHAPI_NO_RESULTS not in str(data["error"]):
                return SerpResult(error="SearchApi reported an error for this search")
            rows = []
        if not isinstance(rows, list):
            return SerpResult(error="SearchApi returned an unexpected response")
        usable = [row for row in rows if self.has_web_link(row)]
        if rows and not usable:
            return SerpResult(error="SearchApi returned no usable results")
        usable = usable[:limit]
        resolved = self.resolve_redirects(usable) if self.resolve_links else {}
        return SerpResult(data={
            'organic': self.to_organic(usable, resolved),
            'topStories': [],
            'images': [],
            'answerBox': None,
            'peopleAlsoAsk': None,
            'relatedSearches': None,
        })

    def resolve_redirects(self, rows: List[Dict[str, Any]]) -> Dict[str, str]:
        """
        Map each redirect's ``link_token`` to the site's link. Links that are not ready are sent again
        after ``retry_after``, as the API asks. Any failure ends the loop and keeps what was resolved,
        so this never fails the search.
        """
        pending = {row['link_token'] for row in rows
                   if self.is_google_redirect(row['link']) and isinstance(row.get('link_token'), str) and row['link_token']}
        resolved: Dict[str, str] = {}
        deadline = time.monotonic() + SEARCHAPI_RESOLVE_BUDGET
        rounds_without_progress = 0
        while pending and rounds_without_progress < 2:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            tokens = sorted(pending)
            try:
                response = requests.post(url=self.api_url, headers=self.header, params={"engine": "google_resolve"},
                                         json={"results": [{"id": str(i), "link_token": token}
                                                           for i, token in enumerate(tokens)]},
                                         timeout=remaining, allow_redirects=False)
                if response.status_code != 200:
                    break
                data = response.json()
                answers = {row.get('id'): row for row in data['results'] if isinstance(row, dict)}
            except (requests.RequestException, ValueError, KeyError, TypeError):
                break
            before = len(resolved)
            for i, token in enumerate(tokens):
                answer = answers.get(str(i), {})
                if answer.get('link_token') and not answer.get('error'):
                    continue  # Not ready yet.
                pending.discard(token)
                if not answer.get('link_token') and self.has_web_link(answer) and not self.is_google_redirect(answer['link']):
                    resolved[token] = answer['link'].strip()
            rounds_without_progress = 0 if len(resolved) > before else rounds_without_progress + 1
            wait = data.get('retry_after')
            wait = max(0, wait) if isinstance(wait, (int, float)) else 0
            if not pending or time.monotonic() + wait >= deadline:
                break
            time.sleep(wait)
        return resolved

    @staticmethod
    def to_organic(rows: List[Dict[str, Any]], resolved: Dict[str, str]) -> List[Dict[str, Any]]:
        organic = []
        for row in rows:
            url = row['link'].strip()
            title = row.get('title') if isinstance(row.get('title'), str) else ""
            snippet = row.get('snippet')
            domain = row.get('domain')
            if SearchApiIoClient.is_google_redirect(url):
                token = row.get('link_token')
                if isinstance(token, str) and token in resolved:
                    url = resolved[token]
                elif isinstance(domain, str) and domain.strip():
                    # The redirect hides the site, so name it in the title.
                    title = f"{title} ({domain.strip()})".strip()
            entry = {
                'title': title,
                'link': url,
                'snippet': snippet if isinstance(snippet, str) else "",
            }
            if isinstance(row.get('date'), str) and row['date']:
                entry['date'] = row['date']
            organic.append(entry)
        return organic

    @staticmethod
    def has_web_link(row: Any) -> bool:
        link = row.get('link') if isinstance(row, dict) else None
        return isinstance(link, str) and link.strip().lower().startswith(("http://", "https://"))

    @staticmethod
    def is_google_redirect(url: str) -> bool:
        try:
            parts = urlsplit(url.strip())
        except ValueError:
            return False
        return parts.hostname in ("google.com", "www.google.com") and parts.path == "/goto"
