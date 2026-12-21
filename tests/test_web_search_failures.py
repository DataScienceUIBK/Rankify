"""A failed or empty web search must yield no sources instead of crashing. No network access."""

import asyncio
import importlib
import sys
import types
from unittest import mock

import pytest

from rankify.tools.websearch.models.SerpResults import SerpResult

# Optional dependencies of the web search tool; stubbed only when they are not installed.
OPTIONAL_MODULES = {
    "nest_asyncio": {"apply": lambda: None},
    "pyserini.search.lucene": {"LuceneSearcher": object},
    "rankify.tools.websearch.content_scraping.crawler": {"WebScraper": object},
    "rankify.tools.websearch.content_scraping.scrapedResult": {"print_extracted_result": None},
}


@pytest.fixture
def web_modules():
    stubs = {}
    for name, attrs in OPTIONAL_MODULES.items():
        try:
            importlib.import_module(name)
        except ImportError:
            stub = types.ModuleType(name)
            stub.__dict__.update(attrs)
            stubs[name] = stub
    with mock.patch.dict(sys.modules, stubs):
        tools = importlib.import_module("rankify.tools.Tools")
        context = importlib.import_module("rankify.tools.websearch.context.build_search_context")
        yield tools, context


class NoScraping:
    def __init__(self, *args, **kwargs):
        raise AssertionError("nothing should be scraped")


class FailingClient:
    def search_web(self, query, num_results=10, search_location=None):
        return SerpResult(error="rate limited (HTTP 429)")


def test_failed_search_warns_and_returns_no_sources(web_modules, monkeypatch):
    tools, context = web_modules
    monkeypatch.setattr(context, "WebScraper", NoScraping)
    tool = tools.WebSearchTool()
    tool.search_client = FailingClient()
    tool.is_initialized = True

    with pytest.warns(UserWarning, match=r"Web search failed for query 'who wrote hamlet': rate limited"):
        assert tool.forward("who wrote hamlet", num_result=5) == []


@pytest.mark.parametrize("sources", [
    None,
    SerpResult(error="invalid api key"),
    SerpResult(data={}),
    SerpResult(data={"organic": None}),
    SerpResult(data={"organic": []}),
])
def test_build_search_context_without_results(web_modules, monkeypatch, sources):
    _, context = web_modules
    monkeypatch.setattr(context, "WebScraper", NoScraping)
    assert asyncio.run(context.build_search_context(sources)) == []
