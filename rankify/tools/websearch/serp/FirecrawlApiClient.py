import os
from typing import Any, Dict, List, Optional

import requests

from rankify.tools.websearch.models.SerpResults import SerpResult
from rankify.tools.websearch.serp.SearchAPIClient import SearchAPIClient

FIRECRAWL_API_BASE_URL = "https://api.firecrawl.dev/v2"
FIRECRAWL_SEARCH_URL = f"{FIRECRAWL_API_BASE_URL}/search"
FIRECRAWL_SCRAPE_URL = f"{FIRECRAWL_API_BASE_URL}/scrape"
FIRECRAWL_ORIGIN = "rankify"
FIRECRAWL_MAX_QUERY_CHARS = 500
FIRECRAWL_MAX_RESULTS = 100


class FirecrawlApiClient(SearchAPIClient):
    """
    Search and scrape API client for Firecrawl (https://docs.firecrawl.dev/api-reference/endpoint/search).

    Reads the API key from ``api_key`` or the ``FIRECRAWL_API_KEY`` env var. When no key is set,
    requests run keyless against Firecrawl's v2 endpoints (free within daily per-IP limits).
    Configuring ``FIRECRAWL_API_KEY`` raises rate limits and unlocks Firecrawl Alexandria data
    providers.

    Results are returned in the same ``organic`` shape as ``SerperApiClient`` (title, link,
    snippet, date), so ``build_search_context`` and ``OnlineRetriever`` work unchanged.
    """

    def __init__(
        self,
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        timeout: int = 30,
    ):
        self.api_key = (api_key or os.getenv("FIRECRAWL_API_KEY") or "").strip()
        resolved_base = (base_url or os.getenv("FIRECRAWL_API_URL") or FIRECRAWL_API_BASE_URL).strip().rstrip("/")
        self.api_url = f"{resolved_base}/search"
        self.scrape_api_url = f"{resolved_base}/scrape"
        self.timeout = timeout
        self.header = {
            "Accept": "application/json",
            "Content-Type": "application/json",
        }
        if self.api_key:
            self.header["Authorization"] = f"Bearer {self.api_key}"

    def search_web(
        self,
        query: str,
        num_results: int = 10,
        search_location: Optional[str] = None,
        scrape_formats: Optional[List[str]] = None,
    ) -> SerpResult[Dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            return SerpResult(error="query is required")
        try:
            limit = max(1, min(int(num_results), FIRECRAWL_MAX_RESULTS))
        except (TypeError, ValueError):
            limit = 10

        payload: Dict[str, Any] = {
            "query": query.strip()[:FIRECRAWL_MAX_QUERY_CHARS],
            "limit": limit,
            "origin": FIRECRAWL_ORIGIN,
        }
        location = search_location.strip() if isinstance(search_location, str) else ""
        if len(location) == 2 and location.isascii() and location.isalpha():
            payload["country"] = location.upper()
        elif location:
            payload["location"] = location

        if scrape_formats:
            payload["scrapeOptions"] = {"formats": list(scrape_formats)}

        try:
            # Redirects are refused so Bearer credentials never reach another host.
            response = requests.post(
                url=self.api_url,
                headers=self.header,
                json=payload,
                timeout=self.timeout,
                allow_redirects=False,
            )
            if response.is_redirect:
                return SerpResult(
                    error=f"Firecrawl API request failed: unexpected redirect (HTTP {response.status_code})"
                )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return SerpResult(error="Firecrawl API returned an unexpected response")
            if data.get("success") is False:
                err_msg = data.get("error") if isinstance(data.get("error"), str) else "unknown error"
                return SerpResult(error=f"Firecrawl API error: {err_msg}")
            body = data.get("data")
            if isinstance(body, dict) and isinstance(body.get("web"), list):
                web_items = body["web"]
            elif isinstance(body, list):
                web_items = body
            else:
                return SerpResult(error="Firecrawl API returned an unexpected response")

            results = {
                "organic": self.to_organic(web_items)[:limit],
                "topStories": [],
                "images": [],
                "answerBox": None,
                "peopleAlsoAsk": None,
                "relatedSearches": None,
            }
            return SerpResult(data=results)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            if status == 429 and not self.api_key:
                return SerpResult(
                    error="Firecrawl API request failed (HTTP 429); set FIRECRAWL_API_KEY for higher rate limits"
                )
            return SerpResult(error=f"Firecrawl API request failed (HTTP {status})")
        except requests.RequestException as e:
            return SerpResult(error=f"Firecrawl API request failed: {type(e).__name__}")
        except Exception as e:
            return SerpResult(error=f"Unexpected error {str(e)}")

    def scrape_url(
        self,
        url: str,
        formats: Optional[List[str]] = None,
    ) -> SerpResult[Dict[str, Any]]:
        """
        Scrape a single URL through Firecrawl's v2 ``/scrape`` endpoint into Markdown or structured formats.
        """
        if not isinstance(url, str) or not url.strip().lower().startswith(("http://", "https://")):
            return SerpResult(error="url must start with http:// or https://")

        payload: Dict[str, Any] = {
            "url": url.strip(),
            "formats": list(formats) if formats else ["markdown"],
            "origin": FIRECRAWL_ORIGIN,
        }
        try:
            response = requests.post(
                url=self.scrape_api_url,
                headers=self.header,
                json=payload,
                timeout=self.timeout,
                allow_redirects=False,
            )
            if response.is_redirect:
                return SerpResult(
                    error=f"Firecrawl API request failed: unexpected redirect (HTTP {response.status_code})"
                )
            response.raise_for_status()
            data = response.json()
            if not isinstance(data, dict):
                return SerpResult(error="Firecrawl API returned an unexpected response")
            if data.get("success") is False:
                err_msg = data.get("error") if isinstance(data.get("error"), str) else "unknown error"
                return SerpResult(error=f"Firecrawl API error: {err_msg}")
            body = data.get("data")
            if not isinstance(body, dict):
                return SerpResult(error="Firecrawl API returned an unexpected response")
            return SerpResult(data=body)
        except requests.HTTPError as e:
            status = e.response.status_code if e.response is not None else "unknown"
            if status == 429 and not self.api_key:
                return SerpResult(
                    error="Firecrawl API request failed (HTTP 429); set FIRECRAWL_API_KEY for higher rate limits"
                )
            return SerpResult(error=f"Firecrawl API request failed (HTTP {status})")
        except requests.RequestException as e:
            return SerpResult(error=f"Firecrawl API request failed: {type(e).__name__}")
        except Exception as e:
            return SerpResult(error=f"Unexpected error {str(e)}")

    @staticmethod
    def to_organic(items: List[Any]) -> List[Dict[str, Any]]:
        organic = []
        for item in items:
            if not isinstance(item, dict):
                continue
            url = item.get("url")
            if not isinstance(url, str) or not url.strip().lower().startswith(("http://", "https://")):
                continue
            title = item.get("title")
            snippet = item.get("description")
            if not isinstance(snippet, str):
                snippet = item.get("snippet")
            entry: Dict[str, Any] = {
                "title": title if isinstance(title, str) else "",
                "link": url.strip(),
                "snippet": snippet if isinstance(snippet, str) else "",
            }
            if isinstance(item.get("date"), str) and item["date"]:
                entry["date"] = item["date"]
            if isinstance(item.get("markdown"), str) and item["markdown"]:
                entry["markdown"] = item["markdown"]
            organic.append(entry)
        return organic
