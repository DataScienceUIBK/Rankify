"""Cached document embeddings must only be reused for the corpus they were built from."""

import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from rankify.dataset.dataset import Answer, Document, Question

pytest.importorskip("faiss")

ROOT = Path(__file__).resolve().parents[1]
WORDS = ["paris", "tokyo", "piano", "guitar"]

CITIES = [
    {"id": "c0", "text": "Paris is in France."},
    {"id": "c1", "text": "Tokyo is in Japan."},
]
MUSIC = [
    {"id": "m0", "text": "A piano has 88 keys."},
    {"id": "m1", "text": "A guitar has six strings."},
]

# (module, class, constructor arguments)
RETRIEVERS = [
    pytest.param(
        "api_embedding_retriever",
        "APIEmbeddingRetriever",
        {"provider": "openai", "api_key": "unused"},
        id="api",
    ),
    pytest.param("reasonir_retriever", "ReasonIRRetriever", {"device": "cpu"}, id="reasonir"),
    pytest.param("bge_reasoner_retriever", "BgeReasonerRetriever", {"device": "cpu"}, id="bge_reasoner"),
    pytest.param(
        "reasonembed_retriever",
        "ReasonEmbedRetriever",
        {"model_id": "qwen3-4b", "device": "cpu"},
        id="reasonembed",
    ),
    pytest.param(
        "diver_dense_retriever",
        "DiverDenseRetriever",
        {"model_id": "sbert", "device": "cpu"},
        id="diver_dense",
    ),
]


def _embed(texts):
    """One dimension per word in WORDS, so a query matches the passage that shares its word."""
    vectors = np.array([[text.lower().count(word) for word in WORDS] for text in texts], dtype=np.float32)
    return vectors + 1e-3


class _Encoder:
    """Stands in for SentenceTransformer and records how many texts each call embeds."""

    calls = []

    def __init__(self, *args, **kwargs):
        pass

    def to(self, device):
        return self

    def encode(self, texts, **kwargs):
        _Encoder.calls.append(len(texts))
        return _embed(texts)


class _OpenAIClient:
    """Stands in for openai.OpenAI."""

    def __init__(self, api_key):
        self.embeddings = self

    def create(self, input, model):
        _Encoder.calls.append(len(input))
        return types.SimpleNamespace(data=[types.SimpleNamespace(embedding=row) for row in _embed(input).tolist()])


def _cosine_similarity(a, b):
    return torch.nn.functional.normalize(a, dim=1) @ torch.nn.functional.normalize(b, dim=1).T


@pytest.fixture
def make_retriever(tmp_path, monkeypatch):
    """Build a retriever with its real cache code; only the embedding model is replaced."""
    evaluate = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
    evaluate.has_answers = lambda text, answers, tokenizer: False
    evaluate.SimpleTokenizer = object
    pairwise = types.ModuleType("torchmetrics.functional.pairwise")
    pairwise.pairwise_cosine_similarity = _cosine_similarity
    sentence_transformers = types.ModuleType("sentence_transformers")
    sentence_transformers.SentenceTransformer = _Encoder
    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(ROOT / "rankify" / "retrievers")]

    monkeypatch.chdir(tmp_path)
    _Encoder.calls = []
    stubs = {
        "pyserini": types.ModuleType("pyserini"),
        "pyserini.eval": types.ModuleType("pyserini.eval"),
        "pyserini.eval.evaluate_dpr_retrieval": evaluate,
        "torchmetrics": types.ModuleType("torchmetrics"),
        "torchmetrics.functional": types.ModuleType("torchmetrics.functional"),
        "torchmetrics.functional.pairwise": pairwise,
        "sentence_transformers": sentence_transformers,
        "rankify.retrievers": package,
    }
    for name in [name for name in sys.modules if name.startswith("rankify.retrievers.")]:
        monkeypatch.delitem(sys.modules, name)
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)

    def make(module_name, class_name, corpus_path, **kwargs):
        module = importlib.import_module(f"rankify.retrievers.{module_name}")
        if module_name == "api_embedding_retriever":
            monkeypatch.setattr(module, "OPENAI_AVAILABLE", True)
            monkeypatch.setattr(module, "_openai_module", types.SimpleNamespace(OpenAI=_OpenAIClient), raising=False)
        if module_name == "diver_dense_retriever":
            monkeypatch.setattr(module, "GRITLM_AVAILABLE", True)
            monkeypatch.setattr(module, "GritLM", _Encoder, raising=False)
        return getattr(module, class_name)(corpus_path=corpus_path, cache_dir="cache", n_docs=1, **kwargs)

    yield make
    # These were imported against the stubs above, so later tests must not see them.
    for name in [name for name in sys.modules if name.startswith("rankify.retrievers.")]:
        del sys.modules[name]


def _write(path, rows):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _top_id(retriever, query):
    document = Document(question=Question(query), answers=Answer([]), contexts=[])
    return retriever.retrieve([document])[0].contexts[0].id


@pytest.mark.parametrize(
    "first_path, second_path",
    [
        ("data/cities.jsonl", "data/music.jsonl"),
        ("cities/corpus.jsonl", "music/corpus.jsonl"),
        ("cities.jsonl", "music.jsonl"),
    ],
    ids=["same_folder", "same_file_name", "no_folder"],
)
@pytest.mark.parametrize("module_name, class_name, kwargs", RETRIEVERS)
def test_second_corpus_gets_its_own_embeddings(
    make_retriever, module_name, class_name, kwargs, first_path, second_path
):
    make_retriever(module_name, class_name, _write(first_path, CITIES), **kwargs)
    music = make_retriever(module_name, class_name, _write(second_path, MUSIC), **kwargs)

    assert _top_id(music, "guitar") == "m1"


@pytest.mark.parametrize("module_name, class_name, kwargs", RETRIEVERS)
def test_edited_corpus_is_embedded_again(make_retriever, module_name, class_name, kwargs):
    path = _write("data/corpus.jsonl", CITIES)
    make_retriever(module_name, class_name, path, **kwargs)
    _write(path, [CITIES[0], MUSIC[1], CITIES[1]])
    edited = make_retriever(module_name, class_name, path, **kwargs)

    assert _top_id(edited, "guitar") == "m1"


@pytest.mark.parametrize("module_name, class_name, kwargs", RETRIEVERS)
def test_unchanged_corpus_still_uses_the_cache(make_retriever, module_name, class_name, kwargs):
    path = _write("data/corpus.jsonl", CITIES)
    make_retriever(module_name, class_name, path, **kwargs)
    assert _Encoder.calls == [2]

    again = make_retriever(module_name, class_name, path, **kwargs)

    assert _Encoder.calls == [2]
    assert _top_id(again, "tokyo") == "c1"


@pytest.mark.parametrize(
    "module_name, class_name, kwargs, change",
    [
        ("reasonir_retriever", "ReasonIRRetriever", {}, {"checkpoint": "my/model"}),
        ("reasonir_retriever", "ReasonIRRetriever", {}, {"doc_instruction": "Passage: "}),
        ("reasonir_retriever", "ReasonIRRetriever", {"doc_instruction": "{task}: "}, {"task": "qa"}),
        ("reasonir_retriever", "ReasonIRRetriever", {}, {"doc_max_length": 64}),
        ("bge_reasoner_retriever", "BgeReasonerRetriever", {}, {"checkpoint": "my/model"}),
        ("reasonembed_retriever", "ReasonEmbedRetriever", {"model_id": "qwen3-4b"}, {"checkpoint": "my/model"}),
        ("diver_dense_retriever", "DiverDenseRetriever", {"model_id": "grit"}, {"checkpoint": "my/model"}),
        ("diver_dense_retriever", "DiverDenseRetriever", {"model_id": "grit"}, {"instruction_document": "Passage: "}),
        ("diver_dense_retriever", "DiverDenseRetriever", {"model_id": "grit"}, {"doc_max_length": 64}),
    ],
)
def test_changed_document_encoding_is_embedded_again(make_retriever, module_name, class_name, kwargs, change):
    path = _write("data/corpus.jsonl", CITIES)
    make_retriever(module_name, class_name, path, device="cpu", **kwargs)
    make_retriever(module_name, class_name, path, device="cpu", **{**kwargs, **change})

    assert _Encoder.calls == [2, 2]
