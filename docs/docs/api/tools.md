# Tools Module

The tools module provides utilities for web search and other agent-based capabilities.

## WebSearchTool

The `WebSearchTool` enables real-time web search capabilities for RAG applications.

### Usage

```python
from rankify.tools.Tools import WebSearchTool

# Initialize the tool
search_tool = WebSearchTool(
    search_provider='serper',
    search_provider_api_key='your-api-key'
)

# Setup (loads necessary components)
search_tool.setup()

# Perform search
results = search_tool.forward("What is RAG in NLP?", num_result=10)
print(results)
```

### Search providers

`search_provider` picks the backend. The default is `'serper'`, which reads `SERPER_API_KEY` and `SERPER_API_URL` from the environment when no key is passed.

`'keenable'` uses the [Keenable search API](https://docs.keenable.ai/api-reference/search) and reads `KEENABLE_API_KEY` when no key is passed. To try it without a key, set `KEENABLE_KEYLESS=1`; keyless calls are rate-limited per IP address. Results come back in the same `organic` shape (title, link, snippet), so the rest of the pipeline is unchanged.

```python
search_tool = WebSearchTool(search_provider='keenable')  # uses KEENABLE_API_KEY
```

`'parallel'` uses Parallel's free [MCP server](https://docs.parallel.ai/integrations/mcp/quickstart) at `https://mcp.parallel.ai/mcp`. It needs no key and no extra dependency. Nothing is sent to Parallel unless you pick this provider.

```python
search_tool = WebSearchTool(search_provider='parallel')
```

- **What is sent:** the query text, turned into one objective and up to three short keyword queries, plus the `User-Agent: Rankify` header. No API key (even if you pass `search_provider_api_key`), no other context.
- **`site:` filters:** `site:example.com` is reduced to the bare domain (paths are dropped) and results from other domains are removed locally.
- **Limits:** anonymous access is free and rate-limited. A rate limit, timeout (30 seconds per search) or server error comes back as an error `SerpResult`; there is no automatic fallback to another provider. `search_location` is ignored, and Parallel may return fewer results than `num_result`.
- **To switch back**, drop the argument or pass `search_provider='serper'`.

`'tinyfish'` uses the [TinyFish Search API](https://docs.tinyfish.ai/tinysearch/api/search) and reads `TINYFISH_API_KEY` when no key is passed. It returns up to ten ranked results (title, link, snippet and, when known, a date) in the same `organic` shape. When you call `TinyFishApiClient.search_web` directly, a two-letter `search_location` such as `'us'` is sent as TinyFish's `location` country code; `WebSearchTool` and the online retriever don't pass one. Requests also send an `X-TF-Client-Name: rankify` header.

```python
search_tool = WebSearchTool(search_provider='tinyfish')  # uses TINYFISH_API_KEY
```

`'searchapi'` uses [SearchApi's Google engine](https://www.searchapi.io/docs/google) and reads `SEARCHAPI_API_KEY` when no key is passed. It returns up to ten organic results (title, link, snippet and, when known, a date) in the same `organic` shape. When you call `SearchApiIoClient.search_web` directly, a two-letter `search_location` such as `'us'` is sent as Google's `gl` country code. Google returns many links as `google.com/goto` redirects, which often show the scraper a waiting page instead of the site. They are swapped for the site's own link through the [Google Resolve API](https://www.searchapi.io/docs/google-resolve-api), which can add up to a minute to a search. A link that could not be resolved in that time stays a redirect, with the site's domain in the title. Set `SEARCHAPI_RESOLVE_LINKS=0` to skip this step.

```python
search_tool = WebSearchTool(search_provider='searchapi')  # uses SEARCHAPI_API_KEY
```

`'firecrawl'` uses the [Firecrawl v2 API](https://docs.firecrawl.dev/api-reference/endpoint/search) (`Search` and `Scrape`) returning clean Markdown or structured data. It works keyless within daily per-IP limits when no key is set, or reads `FIRECRAWL_API_KEY` for higher rate limits and access to data providers and 41M+ life sciences papers via [Firecrawl Alexandria](https://alexandria.firecrawl.dev/categories/research).

Results come back in the same `organic` shape (`title`, `link`, `snippet`). You can also call `FirecrawlApiClient.scrape_url` directly to fetch clean Markdown or structured data for a single URL.

```python
search_tool = WebSearchTool(search_provider='firecrawl')  # optional FIRECRAWL_API_KEY
```

`'tavily'` uses the [Tavily Search API](https://docs.tavily.com/documentation/api-reference/endpoint/search) and reads `TAVILY_API_KEY` when no key is passed. It returns up to twenty ranked results (title, link, snippet and, when known, a published date) in the same `organic` shape.

```python
search_tool = WebSearchTool(search_provider='tavily')  # uses TAVILY_API_KEY
```

The online retriever takes the same option:

```python
from rankify.retrievers.retriever import Retriever

retriever = Retriever(method="online", n_docs=5, search_provider="keenable")  # or "parallel", "tinyfish", "searchapi", "firecrawl", "tavily"
```

## API Reference

::: rankify.tools.Tools
    options:
        show_source: true
        members: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
