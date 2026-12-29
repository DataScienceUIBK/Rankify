"""The BGE retriever must find the passages of an index built from the user's own corpus."""

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch  # noqa: F401 - avoid reloading torch inside mock.patch.dict

from rankify.dataset.dataset import Answer, Document, Question

REPO_ROOT = Path(__file__).resolve().parents[1]
RETRIEVERS = REPO_ROOT / "rankify" / "retrievers"


def _load(name, path, stubs):
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module


@pytest.fixture(scope="module")
def modules():
    """The TSV writer of the indexers and the BGE retriever, without pyserini and h5py."""
    dpr = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
    dpr.has_answers = lambda text, answers, tokenizer: any(a in text for a in answers)
    dpr.SimpleTokenizer = object
    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(RETRIEVERS)]
    stubs = {
        "h5py": types.ModuleType("h5py"),
        "pyserini": types.ModuleType("pyserini"),
        "pyserini.eval": types.ModuleType("pyserini.eval"),
        "pyserini.eval.evaluate_dpr_retrieval": dpr,
        "rankify.retrievers": package,
    }
    converters = _load(
        "rankify.indexing.format_converters",
        REPO_ROOT / "rankify" / "indexing" / "format_converters.py",
        stubs,
    )
    bge = _load("rankify.retrievers.bge_retriever", RETRIEVERS / "bge_retriever.py", stubs)
    return converters.to_tsv, bge.BGERetriever


class _EveryPassage:
    """Search index that returns every passage, in the order of the corpus."""

    d = 4

    def __init__(self, count):
        self.count = count

    def search(self, queries, k):
        order = np.tile(np.arange(self.count), (len(queries), 1))
        return np.ones_like(order, dtype=np.float32), order


def _retriever(bge_cls, passage_path, doc_ids):
    retriever = bge_cls.__new__(bge_cls)
    retriever.passage_path = str(passage_path)
    retriever.doc_ids = doc_ids
    retriever.doc_texts = retriever._load_tsv()
    retriever.index = _EveryPassage(len(doc_ids))
    retriever.batch_size = 4
    retriever.n_docs = len(doc_ids)
    retriever.tokenizer_simple = None
    retriever._encode_queries = lambda queries: np.zeros((len(queries), 4), dtype=np.float32)
    return retriever


def _search(modules, tmp_path, corpus):
    """Write `corpus` the way BGEIndexer does and return what a search gives back."""
    to_tsv, bge_cls = modules
    source = tmp_path / "corpus.jsonl"
    source.write_text("\n".join(json.dumps(doc) for doc in corpus), encoding="utf-8")
    passages = to_tsv(str(source), tmp_path, 1024, 1)
    retriever = _retriever(bge_cls, passages, [doc["id"] for doc in corpus])
    document = Document(Question("physicist"), Answer(["Einstein"]), [])
    return retriever.retrieve([document])[0].contexts


PEOPLE = [
    ("Albert Einstein", "Albert Einstein was a theoretical physicist"),
    ("Isaac Newton", "Isaac Newton was a mathematician"),
    ("Marie Curie", "Marie Curie was a physicist and chemist"),
]


@pytest.mark.parametrize(
    "ids",
    [
        ["doc1", "doc2", "doc3"],  # the ids of the custom dataset tutorial
        ["doc_a_1", "doc_a_2", "doc_a_3"],
        ["1", "2", "3"],
        [1, 2, 3],
        ["einstein", "newton", "curie"],
    ],
)
def test_every_passage_of_a_custom_corpus_is_found(modules, tmp_path, ids):
    corpus = [{"id": i, "title": t, "text": x} for i, (t, x) in zip(ids, PEOPLE)]

    contexts = _search(modules, tmp_path, corpus)

    assert [(c.id, c.title, c.text) for c in contexts] == [
        (i, t, x) for i, (t, x) in zip(ids, PEOPLE)
    ]
    assert [c.has_answer for c in contexts] == [True, False, False]


def test_passage_with_an_empty_title_is_found(modules, tmp_path):
    corpus = [{"id": "a", "title": "", "text": "first"}, {"id": "b", "title": "", "text": "second"}]

    contexts = _search(modules, tmp_path, corpus)

    assert [(c.title, c.text) for c in contexts] == [("", "first"), ("", "second")]


def test_header_of_a_downloaded_passage_file_is_not_a_passage(modules, tmp_path):
    _, bge_cls = modules
    passages = tmp_path / "psgs_w100.tsv"
    passages.write_text("id\ttext\ttitle\n1\tAaron is a prophet\tAaron\n", encoding="utf-8")

    retriever = _retriever(bge_cls, passages, ["1"])

    assert retriever.doc_texts == {"1": {"text": "Aaron is a prophet", "title": "Aaron"}}


def test_passage_file_that_keeps_the_original_ids_is_found(modules, tmp_path):
    _, bge_cls = modules
    passages = tmp_path / "passages.tsv"
    passages.write_text("doc1\tfirst\tA\n1\tsecond\tB\n", encoding="utf-8")

    retriever = _retriever(bge_cls, passages, ["doc1", "1"])
    document = Document(Question("q"), Answer([]), [])

    assert [c.text for c in retriever.retrieve([document])[0].contexts] == ["first", "second"]
