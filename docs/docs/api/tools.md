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

The online retriever takes the same option:

```python
from rankify.retrievers.retriever import Retriever

retriever = Retriever(method="online", n_docs=5, search_provider="keenable")  # or "parallel"
```

## API Reference

::: rankify.tools.Tools
    options:
        show_source: true
        members: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
