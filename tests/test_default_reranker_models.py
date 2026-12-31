"""A reranker that is given no model name should get a model that belongs to it."""

import sys
import types
from pathlib import Path

import pytest

from rankify.pipeline import Pipeline
from rankify.utils.pre_defind_models import HF_PRE_DEFIND_MODELS

from .stubbed_import import import_with_stubs

RERANKING = Path(__file__).resolve().parents[1] / "rankify" / "models" / "reranking.py"


class Ranker:
    """Stands in for every reranker and keeps the arguments it was created with."""

    def __init__(self, **arguments):
        self.arguments = arguments


@pytest.fixture
def reranking(monkeypatch):
    """`rankify.models.reranking`, creating a `Ranker` for every method."""
    methods = {method: Ranker for method in HF_PRE_DEFIND_MODELS}
    module = import_with_stubs(
        "rankify.models.reranking",
        RERANKING,
        {"rankify.utils.pre_defined_methods": types.SimpleNamespace(METHOD_MAP=methods)},
    )
    monkeypatch.setitem(sys.modules, "rankify.models.reranking", module)
    # The package too, so its heavy __init__ module is not imported
    monkeypatch.setitem(sys.modules, "rankify.retrievers", types.ModuleType("rankify.retrievers"))
    retriever = types.SimpleNamespace(Retriever=lambda **arguments: None)
    monkeypatch.setitem(sys.modules, "rankify.retrievers.retriever", retriever)
    return module


def loaded_model(reranking):
    return reranking.ranker.arguments["model_name"]


@pytest.mark.parametrize(
    "method, model",
    [
        ("flashrank", "ms-marco-MiniLM-L-12-v2"),
        ("monot5", "castorini/monot5-base-msmarco"),
        ("transformer_ranker", "cross-encoder/ms-marco-MiniLM-L-12-v2"),
        ("colbert_ranker", "colbert-ir/colbertv2.0"),
    ],
)
def test_a_method_without_a_model_gets_its_own(reranking, method, model):
    assert loaded_model(reranking.Reranking(method=method)) == model


def test_every_default_is_a_model_of_its_method(reranking):
    for method, model in reranking.DEFAULT_MODELS.items():
        assert model in HF_PRE_DEFIND_MODELS[method], method


def test_a_given_model_is_used(reranking):
    ranker = reranking.Reranking(method="monot5", model_name="monot5-large-msmarco")

    assert loaded_model(ranker) == "castorini/monot5-large-msmarco"


@pytest.mark.parametrize("method", ["monobert", "twolar", "llm2vec", "echorank", "tart"])
def test_a_reranker_with_its_own_default_keeps_it(reranking, method):
    assert loaded_model(reranking.Reranking(method=method)) is None


def test_flashrank_reads_a_model_from_its_folder(reranking):
    ranker = reranking.Reranking(method="flashrank", model_dir="models/own", model_file="own.onnx")

    assert loaded_model(ranker) is None


@pytest.mark.parametrize("method", ["apiranker", "rankgpt-api", "prp-api"])
def test_an_api_reranker_asks_for_a_model(reranking, method):
    with pytest.raises(ValueError, match=f"'{method}' needs a model_name.*{next(iter(HF_PRE_DEFIND_MODELS[method]))}"):
        reranking.Reranking(method=method)


@pytest.mark.parametrize("task", ["rerank", "rag"])
@pytest.mark.parametrize(
    "arguments, model",
    [
        ({}, "ms-marco-MiniLM-L-12-v2"),
        ({"reranker": "monot5"}, "castorini/monot5-base-msmarco"),
        ({"reranker": "monot5", "reranker_model": "monot5-large-msmarco"}, "castorini/monot5-large-msmarco"),
    ],
)
def test_pipeline_uses_a_model_of_its_reranker(reranking, monkeypatch, task, arguments, model):
    monkeypatch.setitem(sys.modules, "rankify.generator", types.ModuleType("rankify.generator"))
    generator = types.SimpleNamespace(Generator=lambda **arguments: None)
    monkeypatch.setitem(sys.modules, "rankify.generator.generator", generator)
    pipeline = Pipeline(task, **arguments)

    pipeline._initialize()

    assert loaded_model(pipeline._reranker) == model


@pytest.mark.parametrize(
    "arguments, model",
    [
        ({}, "ms-marco-MiniLM-L-12-v2"),
        ({"reranker": "monot5"}, "castorini/monot5-base-msmarco"),
        ({"reranker": "monot5", "reranker_model": "monot5-large-msmarco"}, "castorini/monot5-large-msmarco"),
    ],
)
def test_server_uses_a_model_of_its_reranker(reranking, arguments, model):
    pytest.importorskip("fastapi")
    pytest.importorskip("uvicorn")
    from rankify.server.server import RankifyServer

    server = RankifyServer(**arguments)

    server._initialize_components()

    assert loaded_model(server._reranker) == model


@pytest.mark.parametrize("name", ["LangChainRetriever", "LlamaIndexRetriever"])
def test_integration_uses_a_model_of_its_reranker(reranking, name):
    from rankify import integrations

    retriever = getattr(integrations, name)(method="bge", reranker="flashrank")

    retriever._initialize()

    assert loaded_model(retriever._reranker) == "ms-marco-MiniLM-L-12-v2"
