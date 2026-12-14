import os
from typing import Any, Dict, List, Optional

import requests

from rankify.tools.websearch.models.SerpResults import SerpResult
from rankify.tools.websearch.serp.SearchAPIClient import SearchAPIClient

KEENABLE_SEARCH_URL = "https://api.keenable.ai/v1/search"
KEENABLE_PUBLIC_SEARCH_URL = "https://api.keenable.ai/v1/search/public"
KEENABLE_APP_TITLE = "Rankify"
KEENABLE_MAX_RESULTS = 50


class KeenableApiClient(SearchAPIClient):
    """
    Search API client for Keenable (https://docs.keenable.ai/api-reference/search).

    Reads the API key from ``api_key`` or the ``KEENABLE_API_KEY`` env var. Without a key it
    raises, unless ``keyless=True`` (or ``KEENABLE_KEYLESS=1``) is set, in which case it calls the
    keyless endpoint, which is rate-limited per IP address.

    Results are returned in the same ``organic`` shape as ``SerperApiClient`` (title, link,
    snippet, date), so ``build_search_context`` and ``OnlineRetriever`` work unchanged.
    """

    def __init__(self, api_key: Optional[str] = None, keyless: Optional[bool] = None, timeout: int = 10):
        self.api_key = api_key or os.getenv("KEENABLE_API_KEY")
        if keyless is None:
            keyless = os.getenv("KEENABLE_KEYLESS", "").strip().lower() in ("1", "true", "yes")
        if not self.api_key and not keyless:
            raise ValueError(
                "KEENABLE_API_KEY is not set. Pass api_key, set KEENABLE_API_KEY, "
                "or set KEENABLE_KEYLESS=1 to use the rate-limited keyless endpoint."
            )
        self.timeout = timeout
        if self.api_key:
            self.api_url = KEENABLE_SEARCH_URL
            self.header = {"Content-Type": "application/json", "X-API-Key": self.api_key}
        else:
            self.api_url = KEENABLE_PUBLIC_SEARCH_URL
            self.header = {"Content-Type": "application/json", "X-Keenable-Title": KEENABLE_APP_TITLE}

    def search_web(self, query: str, num_results: int = 10, search_location: Optional[str] = None) -> SerpResult[
        Dict[str, Any]]:
        # Keenable has no country parameter, so `search_location` is accepted for interface parity and ignored.
        if not query or not query.strip():
            return SerpResult(error="query is required")
        payload = {"query": query, "max_results": max(1, min(int(num_results), KEENABLE_MAX_RESULTS))}
        try:
            response = requests.post(url=self.api_url, headers=self.header, json=payload, timeout=self.timeout)
            response.raise_for_status()
            data = response.json()
            results = {
                'organic': self.to_organic(data.get('results') or []),
                'topStories': [],
                'images': [],
                'answerBox': None,
                'peopleAlsoAsk': None,
                'relatedSearches': None,
            }
            return SerpResult(data=results)
        except requests.RequestException as e:
            return SerpResult(error=f"Keenable API request failed {str(e)}")
        except Exception as e:
            return SerpResult(error=f"Unexpected error {str(e)}")

    @staticmethod
    def to_organic(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        organic = []
        for item in items:
            if not item.get('url'):
                continue
            entry = {'title': item.get('title') or "", 'link': item['url'], 'snippet': item.get('snippet') or ""}
            if item.get('published_at'):
                entry['date'] = item['published_at']
            organic.append(entry)
        return organic
