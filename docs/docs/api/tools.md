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

The online retriever takes the same option:

```python
from rankify.retrievers.retriever import Retriever

retriever = Retriever(method="online", n_docs=5, search_provider="keenable")
```

## API Reference

::: rankify.tools.Tools
    options:
        show_source: true
        members: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
