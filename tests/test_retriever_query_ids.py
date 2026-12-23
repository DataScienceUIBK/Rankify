"""Regression tests for query ID collisions in Diver and reasoning retrievers."""

import importlib.util
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch

from rankify.dataset.dataset import Answer, Document, Question

ROOT = Path(__file__).resolve().parents[1]

RETRIEVER_SPECS = [
    ("diver_dense_retriever", "DiverDenseRetriever", "dense"),
    ("diver_bm25_retriever", "DiverBM25Retriever", "bm25"),
    ("bge_reasoner_retriever", "BgeReasonerRetriever", "dense"),
    ("reasonembed_retriever", "ReasonEmbedRetriever", "dense"),
    ("reasonir_retriever", "ReasonIRRetriever", "dense"),
]

CORPUS_IDS = ["paris", "berlin", "tokyo"]
CORPUS_TEXTS = [
    "Paris is the capital of France.",
    "Berlin is the capital of Germany.",
    "Tokyo is the capital of Japan.",
]
CORPUS_TITLES = ["France", "Germany", "Japan"]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _simple_has_answers(text, answers, tokenizer=None):
    return any(answer.lower() in text.lower() for answer in answers)


def _cosine_similarity(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_norm = torch.nn.functional.normalize(a.float(), dim=1)
    b_norm = torch.nn.functional.normalize(b.float(), dim=1)
    return a_norm @ b_norm.T


@pytest.fixture
def load_retriever_module():
    """Load a retriever module with optional search/embedding deps stubbed out."""
    stub_names = [
        "pyserini",
        "pyserini.analysis",
        "pyserini.eval",
        "pyserini.eval.evaluate_dpr_retrieval",
        "torchmetrics",
        "torchmetrics.functional",
        "torchmetrics.functional.pairwise",
        "gensim",
        "gensim.corpora",
        "gensim.models",
        "gensim.similarities",
        "sentence_transformers",
        "rankify.retrievers",
        "rankify.retrievers.base_retriever",
        *(f"rankify.retrievers.{mod_name}" for mod_name, _, _ in RETRIEVER_SPECS),
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}

    try:
        pyserini_mod = types.ModuleType("pyserini")
        analysis_mod = types.ModuleType("pyserini.analysis")
        analysis_mod.Analyzer = object
        analysis_mod.get_lucene_analyzer = lambda: None
        eval_mod = types.ModuleType("pyserini.eval")
        dpr_eval_mod = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
        dpr_eval_mod.has_answers = _simple_has_answers
        dpr_eval_mod.SimpleTokenizer = object
        pyserini_mod.analysis = analysis_mod
        pyserini_mod.eval = eval_mod
        sys.modules["pyserini"] = pyserini_mod
        sys.modules["pyserini.analysis"] = analysis_mod
        sys.modules["pyserini.eval"] = eval_mod
        sys.modules["pyserini.eval.evaluate_dpr_retrieval"] = dpr_eval_mod

        tm_mod = types.ModuleType("torchmetrics")
        tm_func_mod = types.ModuleType("torchmetrics.functional")
        tm_pair_mod = types.ModuleType("torchmetrics.functional.pairwise")
        tm_pair_mod.pairwise_cosine_similarity = _cosine_similarity
        sys.modules["torchmetrics"] = tm_mod
        sys.modules["torchmetrics.functional"] = tm_func_mod
        sys.modules["torchmetrics.functional.pairwise"] = tm_pair_mod

        for name in ["gensim", "gensim.corpora", "gensim.models", "gensim.similarities"]:
            mod = types.ModuleType(name)
            mod.Dictionary = object
            mod.LuceneBM25Model = object
            mod.SparseMatrixSimilarity = object
            sys.modules[name] = mod

        st_mod = types.ModuleType("sentence_transformers")
        st_mod.SentenceTransformer = object
        sys.modules["sentence_transformers"] = st_mod

        pkg = types.ModuleType("rankify.retrievers")
        pkg.__path__ = [str(ROOT / "rankify/retrievers")]
        sys.modules["rankify.retrievers"] = pkg

        base_mod = types.ModuleType("rankify.retrievers.base_retriever")
        base_mod.BaseRetriever = type("BaseRetriever", (), {})
        sys.modules["rankify.retrievers.base_retriever"] = base_mod

        loaded = {}

        def _get(mod_name):
            if mod_name not in loaded:
                loaded[mod_name] = _load(
                    f"rankify.retrievers.{mod_name}",
                    f"rankify/retrievers/{mod_name}.py",
                )
            return loaded[mod_name]

        yield _get
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class _FakeAnalyzer:
    def analyze(self, text):
        return text.lower().replace("?", "").split()


class _FakeDictionary:
    def doc2bow(self, tokens):
        return tokens


class _FakeBM25Model:
    def __getitem__(self, bow):
        return bow


class _FakeBM25Index:
    def __getitem__(self, tokens):
        if "france" in tokens:
            return np.array([3.0, 0.2, 0.1], dtype=np.float32)
        if "germany" in tokens:
            return np.array([0.1, 2.5, 0.2], dtype=np.float32)
        if "japan" in tokens:
            return np.array([0.2, 0.1, 4.0], dtype=np.float32)
        return np.array([0.0, 0.0, 0.0], dtype=np.float32)


def _build_retriever(module, cls_name, kind, n_docs=1):
    cls = getattr(module, cls_name)
    retriever = cls.__new__(cls)
    retriever.n_docs = n_docs
    retriever.doc_ids = list(CORPUS_IDS)
    retriever.doc_texts = list(CORPUS_TEXTS)
    retriever.doc_titles = list(CORPUS_TITLES)
    retriever._docid_to_idx = {doc_id: idx for idx, doc_id in enumerate(CORPUS_IDS)}
    retriever.tokenizer_simple = None
    retriever.simple_tokenizer = None

    if kind == "bm25":
        retriever.normalize_scores = False
        retriever.analyzer = _FakeAnalyzer()
        retriever.dictionary = _FakeDictionary()
        retriever.model = _FakeBM25Model()
        retriever.bm25_index = _FakeBM25Index()
    else:
        basis = np.eye(3, dtype=np.float32)
        retriever.doc_emb = basis
        retriever.task = "retrieval"
        retriever.query_instruction = ""
        retriever.query_max_length = 64

        def _fake_encode(queries, **kwargs):
            if not queries:
                return np.empty((0, 3), dtype=np.float32)
            rows = []
            for q in queries:
                lower = q.lower()
                if "france" in lower:
                    rows.append(basis[0])
                elif "germany" in lower:
                    rows.append(basis[1])
                else:
                    rows.append(basis[2])
            return np.stack(rows, axis=0)

        retriever._encode_queries = _fake_encode
        retriever._encode = _fake_encode

    return retriever


def _make_documents():
    return [
        Document(Question("Capital of France?"), Answer(["Paris"])),
        Document(Question("Capital of Germany?"), Answer(["Berlin"])),
        Document(Question("Capital of Japan?"), Answer(["Tokyo"])),
    ]


@pytest.mark.parametrize("mod_name,cls_name,kind", RETRIEVER_SPECS)
def test_default_document_ids_do_not_collide(load_retriever_module, mod_name, cls_name, kind):
    module = load_retriever_module(mod_name)
    retriever = _build_retriever(module, cls_name, kind, n_docs=1)
    docs = _make_documents()
    original_ids = [doc.id for doc in docs]

    results = retriever.retrieve(docs)

    assert original_ids == ["None", "None", "None"]
    assert [doc.id for doc in results] == original_ids
    assert [doc.contexts[0].id for doc in results] == ["paris", "berlin", "tokyo"]
    assert [doc.contexts[0].has_answer for doc in results] == [True, True, True]
    if kind == "bm25":
        assert [doc.contexts[0].score for doc in results] == pytest.approx([3.0, 2.5, 4.0])
    else:
        assert [doc.contexts[0].score for doc in results] == pytest.approx([1.0, 1.0, 1.0])


@pytest.mark.parametrize("mod_name,cls_name,kind", RETRIEVER_SPECS)
def test_duplicate_and_none_ids_keep_each_documents_results(load_retriever_module, mod_name, cls_name, kind):
    module = load_retriever_module(mod_name)
    retriever = _build_retriever(module, cls_name, kind, n_docs=2)
    docs = _make_documents()
    docs[0].id = None
    docs[1].id = 0
    docs[2].id = "0"
    original_ids = [doc.id for doc in docs]

    results = retriever.retrieve(docs)

    assert [doc.id for doc in results] == original_ids
    assert [doc.contexts[0].id for doc in results] == ["paris", "berlin", "tokyo"]
    assert all(len(doc.contexts) == 2 for doc in results)
    assert all(doc.contexts[0].has_answer is True for doc in results)


@pytest.mark.parametrize("mod_name,cls_name,kind", RETRIEVER_SPECS)
def test_duplicate_string_ids_preserve_distinct_rankings(load_retriever_module, mod_name, cls_name, kind):
    module = load_retriever_module(mod_name)
    retriever = _build_retriever(module, cls_name, kind, n_docs=1)
    docs = [
        Document(Question("Capital of France?"), Answer(["Paris"]), id="dup"),
        Document(Question("Capital of Germany?"), Answer(["Berlin"]), id="dup"),
    ]

    results = retriever.retrieve(docs)

    assert [doc.id for doc in results] == ["dup", "dup"]
    assert [doc.contexts[0].id for doc in results] == ["paris", "berlin"]
    assert [doc.contexts[0].has_answer for doc in results] == [True, True]


@pytest.mark.parametrize("mod_name,cls_name,kind", RETRIEVER_SPECS)
def test_retrieve_empty_documents(load_retriever_module, mod_name, cls_name, kind):
    module = load_retriever_module(mod_name)
    retriever = _build_retriever(module, cls_name, kind, n_docs=2)

    assert retriever.retrieve([]) == []


@pytest.mark.parametrize("mod_name,_cls_name,_kind", RETRIEVER_SPECS)
def test_get_scores_returns_ranked_hits_for_unique_ids(load_retriever_module, mod_name, _cls_name, _kind):
    module = load_retriever_module(mod_name)
    out = module.get_scores(
        query_ids=["q1", "q2"],
        doc_ids=["d0", "d1", "d2"],
        scores=[[0.1, 0.9, 0.4], [0.8, 0.2, 0.5]],
        num_hits=2,
    )

    assert list(out["q1"].items()) == [("d1", 0.9), ("d2", 0.4)]
    assert list(out["q2"].items()) == [("d0", 0.8), ("d2", 0.5)]


@pytest.mark.parametrize("mod_name,_cls_name,_kind", RETRIEVER_SPECS)
@pytest.mark.parametrize("query_ids", [["None", "None"], ["q1", "q1"], [1, "1"]])
def test_get_scores_rejects_duplicate_query_ids(load_retriever_module, mod_name, _cls_name, _kind, query_ids):
    module = load_retriever_module(mod_name)

    with pytest.raises(ValueError, match="Duplicate query_id"):
        module.get_scores(
            query_ids=query_ids,
            doc_ids=["d0", "d1"],
            scores=[[1.0, 0.0], [0.0, 1.0]],
            num_hits=1,
        )
