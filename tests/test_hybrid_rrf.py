"""Regression tests for weighted reciprocal rank fusion."""

import importlib.util
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question

# The retrievers package imports optional search backends (e.g. Pyserini).
# Load the fusion module directly so these algorithm tests run with core deps.
module_path = Path(__file__).resolve().parents[1] / "rankify/retrievers/hybrid_retriever.py"
spec = importlib.util.spec_from_file_location("rankify_hybrid_rrf", module_path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
HybridRetriever = module.HybridRetriever
RetrievalResult = module.RetrievalResult


def result(name, *ids):
    return RetrievalResult(
        retriever_name=name,
        contexts=[Context(id=doc_id, text=doc_id) for doc_id in ids],
        scores=[],
    )


def test_default_rrf_preserves_unweighted_scores():
    retriever = HybridRetriever(rrf_k=60)
    fused = retriever._rrf_fusion([result("sparse", "a", "b"), result("dense", "b", "a")])

    assert [ctx.id for ctx in fused] == ["a", "b"]
    assert fused[0].score == pytest.approx(1 / 61 + 1 / 62)
    assert fused[1].score == pytest.approx(fused[0].score)


def test_rrf_counts_only_the_first_rank_per_retriever():
    rankings = [result("sparse", "a", "b", "b", "c", "d"), result("dense", "d")]
    fused = HybridRetriever()._rrf_fusion(rankings)

    assert [ctx.id for ctx in fused] == ["d", "a", "b", "c"]
    assert [ctx.score for ctx in fused] == pytest.approx(
        [1 / 65 + 1 / 61, 1 / 61, 1 / 62, 1 / 64]
    )


def test_rrf_repeated_idless_text_keeps_the_first_hit():
    first = Context(text="shared", title="first")
    repeat = Context(text="shared", title="later")
    rankings = [RetrievalResult("sparse", [first, repeat], []), result("dense", "b")]
    fused = HybridRetriever(weights=[1, 2])._rrf_fusion(rankings)

    assert [ctx.text for ctx in fused] == ["b", "shared"]
    assert fused[1].title == "first"
    assert fused[1].score == pytest.approx((2 / 3) / 61)


def test_explicit_rrf_weights_change_conflicting_rankings():
    rankings = [result("sparse", "a", "b"), result("dense", "b", "a")]
    sparse_first = HybridRetriever(weights=[0.8, 0.2])._rrf_fusion(rankings)
    dense_first = HybridRetriever(weights=[0.2, 0.8])._rrf_fusion(rankings)

    assert [ctx.id for ctx in sparse_first] == ["a", "b"]
    assert [ctx.id for ctx in dense_first] == ["b", "a"]
    assert sparse_first[0].score == pytest.approx(1.6 / 61 + 0.4 / 62)


def test_rrf_normalizes_three_retriever_weights():
    rankings = [result("sparse", "a"), result("dense_1", "b"), result("dense_2", "c")]
    first = HybridRetriever(dense=["dpr", "bge"], weights=[2, 1, 1])._rrf_fusion(rankings)
    scaled = HybridRetriever(dense=["dpr", "bge"], weights=[0.5, 0.25, 0.25])._rrf_fusion(rankings)

    assert [ctx.id for ctx in first] == ["a", "b", "c"]
    assert [ctx.score for ctx in first] == pytest.approx([ctx.score for ctx in scaled])


@pytest.mark.parametrize("weights", [[0, 0], [-1, 2], [math.nan, 1], [math.inf, 1]])
def test_invalid_rrf_weights_are_rejected(weights):
    with pytest.raises(ValueError, match="RRF weights"):
        HybridRetriever(weights=weights)


@pytest.mark.parametrize("fusion", ["rrf", "weighted", "interleave"])
def test_fusion_keeps_has_answer_and_document_id(fusion):
    from rankify.dataset.dataset import Answer, Document, Question

    class FakeRetriever:
        def __init__(self, ranking):
            self.ranking = ranking

        def retrieve(self, docs):
            contexts = [
                Context(id=doc_id, text=doc_id, score=10.0 - rank, has_answer=doc_id == "gold")
                for rank, doc_id in enumerate(self.ranking)
            ]
            return [Document(question=docs[0].question, answers=docs[0].answers, contexts=contexts, id=docs[0].id)]

    retriever = HybridRetriever(fusion=fusion, n_docs=3)
    retriever._sparse_retriever = FakeRetriever(["gold", "x"])
    retriever._dense_retrievers = [FakeRetriever(["gold", "y"])]
    retriever._initialized = True

    query = Document(question=Question("q"), answers=Answer(["a"]), contexts=[], id=7)
    fused = retriever.retrieve([query])[0]

    assert fused.id == query.id
    assert {ctx.id: ctx.has_answer for ctx in fused.contexts}["gold"] is True


@pytest.mark.parametrize("fusion", ["rrf", "weighted", "interleave"])
def test_fusion_deduplicates_idless_passages_by_full_text(fusion):
    prefix = "Shared document header. " * 5
    first, second = prefix + "First answer", prefix + "Second answer"
    rankings = [
        RetrievalResult("sparse", [Context(text=first), Context(text=second)], [2, 1]),
        RetrievalResult("dense", [Context(text=second), Context(text=first)], [3, 1]),
    ]
    retriever = HybridRetriever(fusion=fusion)
    fused = getattr(retriever, f"_{fusion}_fusion")(rankings)

    assert sorted(ctx.text for ctx in fused) == [first, second]
    if fusion == "rrf":
        assert [ctx.score for ctx in fused] == pytest.approx([1 / 61 + 1 / 62] * 2)


@pytest.mark.parametrize("fusion", ["rrf", "weighted", "interleave"])
def test_fusion_distinguishes_ids_from_text(fusion):
    rankings = [
        RetrievalResult("sparse", [Context(id=0, text="intro"), Context(id="intro", text="other")], [2, 1]),
        RetrievalResult("dense", [Context(id=0, text="updated"), Context(text="intro")], [2, 1]),
    ]
    retriever = HybridRetriever(fusion=fusion)
    fused = getattr(retriever, f"_{fusion}_fusion")(rankings)

    assert len(fused) == 3
    assert {ctx.id for ctx in fused} == {0, "intro", None}


def test_interleave_keeps_distinct_contexts_without_ids_or_text():
    first, second = Context(title="one"), Context(title="two")
    rankings = [
        RetrievalResult("sparse", [first, second], []),
        RetrievalResult("dense", [first], []),
    ]
    assert HybridRetriever()._interleave_fusion(rankings) == [first, second]


def test_weighted_fusion_keeps_hits_with_constant_scores():
    # A retriever whose hits all share one score (for example a single BM25 hit)
    # has no spread to normalise, but its hit must still count as relevant.
    rankings = [
        RetrievalResult("sparse", [Context(id="a", text="a")], [12.0]),
        RetrievalResult("dense", [Context(id="b", text="b"), Context(id="c", text="c")], [0.9, 0.5]),
    ]
    fused = HybridRetriever(fusion="weighted", weights=[0.5, 0.5])._weighted_fusion(rankings)
    scores = {ctx.id: ctx.score for ctx in fused}

    assert scores["a"] == pytest.approx(0.5)
    assert scores["b"] == pytest.approx(0.5)
    assert scores["c"] == pytest.approx(0.0)
    assert [ctx.id for ctx in fused][-1] == "c"


def test_weighted_fusion_counts_only_the_first_hit_per_retriever():
    sparse = [Context(id=doc_id, text=doc_id) for doc_id in ("a", "b", "b", "c")]
    rankings = [RetrievalResult("sparse", sparse, [10.0, 8.0, 7.0, 0.0])]
    rankings.append(RetrievalResult("dense", [Context(id="a", text="a"), Context(id="d", text="d")], [1.0, 0.0]))
    fused = HybridRetriever(fusion="weighted", weights=[0.8, 0.2])._weighted_fusion(rankings)

    assert [ctx.id for ctx in fused][:2] == ["a", "b"]
    assert {ctx.id: ctx.score for ctx in fused} == pytest.approx({"a": 1.0, "b": 0.64, "c": 0.0, "d": 0.0})


@pytest.mark.parametrize("fusion", ["rrf", "weighted", "interleave"])
def test_string_and_integer_ids_are_the_same_passage(fusion):
    # A corpus with integer ids: BM25 returns them as strings, BGE as integers.
    retriever = HybridRetriever(fusion=fusion)
    retriever._initialized = True
    retriever._sparse_retriever = SimpleNamespace(
        retrieve=lambda _: [SimpleNamespace(contexts=[
            Context(id=doc_id, text=f"passage {doc_id}", score=score)
            for doc_id, score in [("7", 9.0), ("0", 8.0), ("3", 1.0)]
        ])]
    )
    retriever._dense_retrievers = [SimpleNamespace(
        retrieve=lambda _: [SimpleNamespace(contexts=[
            Context(id=doc_id, text=f"passage {doc_id}", score=score)
            for doc_id, score in [(0, 0.9), (5, 0.8), (3, 0.1)]
        ])]
    )]
    document = Document(Question("Which passage?"), Answer([]), [])

    fused = retriever.retrieve([document])[0].contexts

    assert sorted(str(ctx.id) for ctx in fused) == ["0", "3", "5", "7"]
    if fusion != "interleave":
        assert str(fused[0].id) == "0"  # the only passage near the top of both lists


@pytest.fixture
def retriever_calls(monkeypatch):
    calls = []

    def create_retriever(**kwargs):
        calls.append(kwargs)
        return SimpleNamespace(retrieve=lambda documents: [SimpleNamespace(contexts=[])])

    monkeypatch.setitem(
        sys.modules, "rankify.retrievers.retriever", SimpleNamespace(Retriever=create_retriever)
    )
    return calls


@pytest.mark.parametrize("device", ["cpu", "cuda:1"])
def test_hybrid_forwards_explicit_device_to_dense_retrievers(retriever_calls, device):
    retriever = HybridRetriever(
        dense=["bge", "contriever"], device=device,
        sparse_index_folder="bm25-index", dense_index_folder="dense-index",
    )
    retriever.retrieve([Document(Question("Which passage?"), Answer([]), [])])

    assert retriever_calls == [
        {"method": "bm25", "n_docs": 100, "index_type": "wiki", "index_folder": "bm25-index"},
        {"method": "bge", "n_docs": 100, "index_type": "wiki",
         "index_folder": "dense-index", "device": device},
        {"method": "contriever", "n_docs": 100, "index_type": "wiki",
         "index_folder": "dense-index", "device": device},
    ]


def test_hybrid_leaves_backend_device_defaults_untouched(retriever_calls):
    for kwargs in ({}, {"device": None}):
        retriever = HybridRetriever(**kwargs)
        retriever.retrieve([Document(Question("Which passage?"), Answer([]), [])])

    assert len(retriever_calls) == 4
    assert all("device" not in call for call in retriever_calls)
