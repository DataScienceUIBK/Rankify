"""Regression test: HyDE must embed the bare question, not the generation prompt."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rankify.dataset.dataset import Answer, Document, Question

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def hyde_module():
    # The retrievers package imports optional backends (Pyserini, torch).
    # Stub those and load hyde_retriever.py directly so this runs with core deps.
    names = [
        "pyserini",
        "pyserini.eval",
        "pyserini.eval.evaluate_dpr_retrieval",
        "rankify.retrievers",
        "rankify.retrievers.base_retriever",
        "rankify.retrievers.index_manager",
        "rankify.retrievers.contriever_retriever",
        "rankify.retrievers.hyde_retriever",
        "rankify.utils.retrievers.hyde",
    ]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        evaluate = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
        evaluate.has_answers = lambda *args, **kwargs: False
        evaluate.SimpleTokenizer = object
        sys.modules["pyserini"] = types.ModuleType("pyserini")
        sys.modules["pyserini.eval"] = types.ModuleType("pyserini.eval")
        sys.modules["pyserini.eval.evaluate_dpr_retrieval"] = evaluate

        package = types.ModuleType("rankify.retrievers")
        package.__path__ = [str(ROOT / "rankify/retrievers")]
        sys.modules["rankify.retrievers"] = package

        base = types.ModuleType("rankify.retrievers.base_retriever")
        base.BaseRetriever = type("BaseRetriever", (), {})
        sys.modules["rankify.retrievers.base_retriever"] = base
        manager = types.ModuleType("rankify.retrievers.index_manager")
        manager.IndexManager = object
        sys.modules["rankify.retrievers.index_manager"] = manager
        contriever = types.ModuleType("rankify.retrievers.contriever_retriever")
        contriever.ContrieverRetriever = object
        sys.modules["rankify.retrievers.contriever_retriever"] = contriever

        promptor = _load("rankify_hyde_promptor", "rankify/utils/retrievers/hyde/promptor.py")
        hyde_utils = types.ModuleType("rankify.utils.retrievers.hyde")
        hyde_utils.Promptor = promptor.Promptor
        hyde_utils.OpenAIGenerator = object
        sys.modules["rankify.utils.retrievers.hyde"] = hyde_utils

        yield _load("rankify.retrievers.hyde_retriever", "rankify/retrievers/hyde_retriever.py")
    finally:
        sys.modules.pop("rankify_hyde_promptor", None)
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class FakeGenerator:
    def generate(self, prompt):
        return ["hypo passage"]


class FakeIndex:
    def search_knn(self, vector, n_docs, index_batch_size=None):
        return [([], [])]


class FakeContriever:
    def __init__(self):
        self.embedded = []
        self.index = FakeIndex()
        self.passage_id_map = {}

    def _embed_queries(self, texts):
        self.embedded.extend(texts)
        return np.ones((1, 4))


def test_hyde_embeds_question_not_prompt(hyde_module):
    retriever = hyde_module.HydeRetriever.__new__(hyde_module.HydeRetriever)
    retriever.promptor = hyde_module.Promptor("web search")
    retriever.n_docs = 2
    retriever.batch_size = 1
    retriever.generator = FakeGenerator()
    retriever.contriever = FakeContriever()
    retriever.tokenizer = None

    retriever.retrieve([Document(Question("who wrote hamlet?"), Answer(["Shakespeare"]))])

    embedded = retriever.contriever.embedded
    assert embedded[0] == "who wrote hamlet"
    assert "hypo passage" in embedded
    assert not any("Please write a passage" in text for text in embedded)
