import functools
import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import faiss
import numpy as np
import pytest
import torch  # noqa: F401 - avoid reloading torch inside mock.patch.dict

from rankify.dataset.dataset import Answer, Document, Question
from rankify.utils.retrievers.contriever.index import Indexer

REPO_ROOT = Path(__file__).resolve().parents[1]


@functools.lru_cache(maxsize=1)
def _load_bge_retriever_class():
    pyserini = types.ModuleType("pyserini")
    pyserini_eval = types.ModuleType("pyserini.eval")
    dpr = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
    dpr.has_answers = lambda text, answers, tok: any(a in text for a in answers)
    dpr.SimpleTokenizer = object
    retrievers_pkg = types.ModuleType("rankify.retrievers")
    retrievers_pkg.__path__ = [str(REPO_ROOT / "rankify" / "retrievers")]

    stubs = {
        "h5py": types.ModuleType("h5py"),
        "pyserini": pyserini,
        "pyserini.eval": pyserini_eval,
        "pyserini.eval.evaluate_dpr_retrieval": dpr,
        "rankify.retrievers": retrievers_pkg,
    }
    module_name = "rankify.retrievers.bge_retriever"
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(
            module_name,
            REPO_ROOT / "rankify" / "retrievers" / "bge_retriever.py",
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        try:
            spec.loader.exec_module(module)
            return module.BGERetriever
        finally:
            sys.modules.pop(module_name, None)


def _make_bge_retriever(index, doc_ids, doc_texts, n_docs, batch_size=4):
    bge_cls = _load_bge_retriever_class()
    retriever = bge_cls.__new__(bge_cls)
    retriever.index = index
    retriever.doc_ids = doc_ids
    retriever.doc_texts = doc_texts
    retriever.batch_size = batch_size
    retriever.n_docs = n_docs
    retriever.tokenizer_simple = None
    return retriever


def _two_doc_embeddings():
    return np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )


def test_indexer_search_knn_filters_faiss_sentinel_when_top_docs_exceeds_ntotal():
    indexer = Indexer(vector_sz=4)
    indexer.index_data(["doc_a", "doc_b"], _two_doc_embeddings())
    queries = np.array(
        [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]],
        dtype=np.float32,
    )

    results = indexer.search_knn(queries, top_docs=5, index_batch_size=1)

    assert len(results) == 2
    ids_0, scores_0 = results[0]
    ids_1, scores_1 = results[1]
    assert ids_0 == ["doc_a", "doc_b"]
    assert ids_1 == ["doc_b", "doc_a"]
    assert scores_0.dtype == np.float32
    assert scores_1.dtype == np.float32
    assert np.allclose(scores_0, [1.0, 0.0])
    assert np.allclose(scores_1, [1.0, 0.0])


def test_indexer_search_knn_handles_empty_index_and_normal_k():
    empty_indexer = Indexer(vector_sz=4)
    query = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    empty_results = empty_indexer.search_knn(query, top_docs=3)
    assert len(empty_results) == 1
    assert empty_results[0][0] == []
    assert empty_results[0][1].shape == (0,)
    assert empty_results[0][1].dtype == np.float32

    populated = Indexer(vector_sz=4)
    populated.index_data(["doc_a", "doc_b"], _two_doc_embeddings())
    normal_ids, normal_scores = populated.search_knn(query, top_docs=1)[0]
    assert normal_ids == ["doc_a"]
    assert np.allclose(normal_scores, [1.0])


def test_indexer_search_knn_skips_out_of_range_indices():
    class _FakeIndex:
        def search(self, q, k):
            return (
                np.array([[0.9, 0.5, 0.1, -3.4e38]], dtype=np.float32),
                np.array([[1, 99, 0, -1]], dtype=np.int64),
            )

    indexer = Indexer(vector_sz=4)
    indexer.index = _FakeIndex()
    indexer.index_id_to_db_id = ["doc_a", "doc_b"]
    query = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)

    doc_ids, scores = indexer.search_knn(query, top_docs=4)[0]
    assert doc_ids == ["doc_b", "doc_a"]
    assert np.allclose(scores, [0.9, 0.1])


def test_bge_retrieve_filters_faiss_sentinel_when_n_docs_exceeds_ntotal():
    index = faiss.IndexFlatIP(4)
    index.add(_two_doc_embeddings())
    query_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    retriever = _make_bge_retriever(
        index=index,
        doc_ids=["doc_a", "doc_b"],
        doc_texts={
            "doc_a": {"text": "Alpha", "title": "A"},
            "doc_b": {"text": "Beta answer", "title": "B"},
        },
        n_docs=5,
    )
    retriever._encode_queries = lambda qs: query_emb
    doc = Document(question=Question("Q?"), answers=Answer(["answer"]), contexts=[])

    retriever.retrieve([doc])

    assert [c.id for c in doc.contexts] == ["doc_a", "doc_b"]
    assert [c.score for c in doc.contexts] == pytest.approx([1.0, 0.0])
    assert [c.has_answer for c in doc.contexts] == [False, True]


def test_bge_retrieve_handles_empty_index_without_errors(capsys):
    index = faiss.IndexFlatIP(4)
    query_emb = np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    retriever = _make_bge_retriever(
        index=index,
        doc_ids=[],
        doc_texts={},
        n_docs=5,
    )
    retriever._encode_queries = lambda qs: query_emb
    doc = Document(question=Question("Q?"), answers=Answer(["answer"]), contexts=[])

    retriever.retrieve([doc])

    assert doc.contexts == []
    assert "Error processing result" not in capsys.readouterr().out


def test_bge_create_context_from_result_returns_none_for_invalid_index():
    retriever = _make_bge_retriever(
        index=faiss.IndexFlatIP(4),
        doc_ids=["doc_a", "doc_b"],
        doc_texts={"doc_a": {"text": "Alpha", "title": "A"}},
        n_docs=2,
    )
    doc = Document(question=Question("Q?"), answers=Answer([]), contexts=[])

    assert retriever._create_context_from_result(-1, -3.4e38, doc) is None
    assert retriever._create_context_from_result(2, 0.0, doc) is None
    ctx = retriever._create_context_from_result(0, 0.75, doc)
    assert ctx is not None
    assert ctx.id == "doc_a"
    assert ctx.score == pytest.approx(0.75)
