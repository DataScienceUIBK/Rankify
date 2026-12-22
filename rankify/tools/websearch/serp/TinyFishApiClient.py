import os
from typing import Any, Dict, List, Optional

import requests

from rankify.tools.websearch.models.SerpResults import SerpResult
from rankify.tools.websearch.serp.SearchAPIClient import SearchAPIClient

TINYFISH_SEARCH_URL = "https://api.search.tinyfish.ai/"
TINYFISH_CLIENT_NAME = "rankify"
TINYFISH_MAX_QUERY_CHARS = 2000
TINYFISH_PAGE_SIZE = 10


class TinyFishApiClient(SearchAPIClient):
    """
    Search API client for TinyFish Search (https://docs.tinyfish.ai/tinysearch/api/search).

    Reads the API key from ``api_key`` or the ``TINYFISH_API_KEY`` env var. The API returns one
    page of about ten ranked results and takes no result count, so ``num_results`` above ten is
    capped at what the first page holds.

    Results are returned in the same ``organic`` shape as ``SerperApiClient`` (title, link,
    snippet, date), so ``build_search_context`` and ``OnlineRetriever`` work unchanged.
    """

    def __init__(self, api_key: Optional[str] = None, timeout: int = 10):
        self.api_key = (api_key or os.getenv("TINYFISH_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("TINYFISH_API_KEY is not set. Pass api_key or set TINYFISH_API_KEY.")
        self.timeout = timeout
        self.api_url = TINYFISH_SEARCH_URL
        self.header = {
            "Accept": "application/json",
            "X-API-Key": self.api_key,
            "X-TF-Client-Name": TINYFISH_CLIENT_NAME,
        }

    def search_web(self, query: str, num_results: int = 10, search_location: Optional[str] = None) -> SerpResult[
        Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return SerpResult(error="query is required")
        params = {"query": query.strip()[:TINYFISH_MAX_QUERY_CHARS]}
        # TinyFish takes a two-letter country code; Serper-style "us" is uppercased.
        location = search_location.strip() if isinstance(search_location, str) else ""
        if len(location) == 2 and location.isascii() and location.isalpha():
            params["location"] = location.upper()
        try:
            limit = max(1, min(int(num_results), TINYFISH_PAGE_SIZE))
        except (TypeError, ValueError):
            limit = TINYFISH_PAGE_SIZE
        try:
            # Redirects are refused so the key header never reaches another host.
            response = requests.get(url=self.api_url, headers=self.header, params=params,
                                    timeout=self.timeout, allow_redirects=False)
            if response.is_redirect:
                return SerpResult(error=f"TinyFish API request failed: unexpected redirect (HTTP {response.status_code})")
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or not isinstance(data.get('results'), list):
                return SerpResult(error="TinyFish API returned an unexpected response")
            results = {
                'organic': self.to_organic(data['results'])[:limit],
                'topStories': [],
                'images': [],
                'answerBox': None,
                'peopleAlsoAsk': None,
                'relatedSearches': None,
            }
            return SerpResult(data=results)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            return SerpResult(error=f"TinyFish API request failed (HTTP {status})")
        except requests.RequestException as e:
            return SerpResult(error=f"TinyFish API request failed: {type(e).__name__}")
        except Exception as e:
            return SerpResult(error=f"Unexpected error {str(e)}")

    @staticmethod
    def to_organic(items: List[Any]) -> List[Dict[str, Any]]:
        organic = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = item.get('url')
            if not isinstance(url, str) or not url.strip().lower().startswith(("http://", "https://")):
                continue
            title = item.get('title')
            snippet = item.get('snippet')
            entry = {
                'title': title if isinstance(title, str) else "",
                'link': url.strip(),
                'snippet': snippet if isinstance(snippet, str) else "",
            }
            if isinstance(item.get('date'), str) and item['date']:
                entry['date'] = item['date']
            organic.append(entry)
        return organic
