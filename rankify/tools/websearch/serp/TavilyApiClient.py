import os
from typing import Any, Dict, List, Optional

import requests

from rankify.tools.websearch.models.SerpResults import SerpResult
from rankify.tools.websearch.serp.SearchAPIClient import SearchAPIClient

TAVILY_SEARCH_URL = "https://api.tavily.com/search"
TAVILY_MAX_QUERY_CHARS = 2000
TAVILY_MAX_RESULTS = 20


class TavilyApiClient(SearchAPIClient):
    """
    Search API client for Tavily Search (https://docs.tavily.com/documentation/api-reference/endpoint/search).

    Reads the API key from ``api_key`` or the ``TAVILY_API_KEY`` env var. Sends POST requests to
    ``https://api.tavily.com/search`` with Bearer authentication and ``search_depth="basic"``.

    Results are returned in the same ``organic`` shape as ``SerperApiClient`` (title, link,
    snippet, date), so ``build_search_context`` and ``OnlineRetriever`` work unchanged.
    """

    def __init__(self, api_key: Optional[str] = None, timeout: int = 10):
        self.api_key = (api_key or os.getenv("TAVILY_API_KEY") or "").strip()
        if not self.api_key:
            raise ValueError("TAVILY_API_KEY is not set. Pass api_key or set TAVILY_API_KEY.")
        self.timeout = timeout
        self.api_url = TAVILY_SEARCH_URL
        self.header = {
            "Accept": "application/json",
            "Content-Type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def search_web(self, query: str, num_results: int = 10, search_location: Optional[str] = None) -> SerpResult[
        Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return SerpResult(error="query is required")
        try:
            limit = max(1, min(int(num_results), TAVILY_MAX_RESULTS))
        except (TypeError, ValueError):
            limit = 10
        payload = {
            "query": query.strip()[:TAVILY_MAX_QUERY_CHARS],
            "max_results": limit,
            "search_depth": "basic",
        }
        try:
            # Redirects are refused so the Authorization header never reaches another host.
            response = requests.post(url=self.api_url, headers=self.header, json=payload,
                                     timeout=self.timeout, allow_redirects=False)
            if response.is_redirect:
                return SerpResult(error=f"Tavily API request failed: unexpected redirect (HTTP {response.status_code})")
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict) or not isinstance(data.get('results'), list):
                return SerpResult(error="Tavily API returned an unexpected response")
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
            return SerpResult(error=f"Tavily API request failed (HTTP {status})")
        except requests.RequestException as e:
            return SerpResult(error=f"Tavily API request failed: {type(e).__name__}")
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
            content = item.get('content')
            entry = {
                'title': title if isinstance(title, str) else "",
                'link': url.strip(),
                'snippet': content if isinstance(content, str) else "",
            }
            if isinstance(item.get('published_date'), str) and item['published_date']:
                entry['date'] = item['published_date']
            organic.append(entry)
        return organic
