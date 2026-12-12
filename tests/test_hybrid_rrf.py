"""Regression tests for weighted reciprocal rank fusion."""

import importlib.util
import math
import sys
from pathlib import Path

import pytest

from rankify.dataset.dataset import Context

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
