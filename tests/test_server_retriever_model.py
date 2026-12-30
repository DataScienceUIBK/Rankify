"""RankifyServer should build its retriever with the configured retriever_model."""

import sys
import types

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from rankify.server.server import RankifyServer


def initialize(monkeypatch, **server_kwargs):
    """Run RankifyServer._initialize_components with recording Retriever and Reranking stubs."""
    calls = {}

    class Retriever:
        def __init__(self, **kwargs):
            calls["retriever"] = kwargs

    class Reranking:
        def __init__(self, **kwargs):
            calls["reranker"] = kwargs

    # Stub the packages too, so their heavy __init__ modules are not imported.
    stubs = {
        "rankify.retrievers": types.ModuleType("rankify.retrievers"),
        "rankify.retrievers.retriever": types.SimpleNamespace(Retriever=Retriever),
        "rankify.models": types.ModuleType("rankify.models"),
        "rankify.models.reranking": types.SimpleNamespace(Reranking=Reranking),
    }
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    RankifyServer(**server_kwargs)._initialize_components()
    return calls


def test_retriever_model_is_passed_as_encoder_name(monkeypatch):
    calls = initialize(monkeypatch, retriever="bge", retriever_model="BAAI/bge-base-en-v1.5")

    assert calls["retriever"] == {
        "method": "bge",
        "n_docs": 100,
        "index_type": "wiki",
        "encoder_name": "BAAI/bge-base-en-v1.5",
    }


def test_retriever_without_model_keeps_its_default_encoder(monkeypatch):
    calls = initialize(monkeypatch, retriever="bm25")

    assert calls["retriever"] == {"method": "bm25", "n_docs": 100, "index_type": "wiki"}
