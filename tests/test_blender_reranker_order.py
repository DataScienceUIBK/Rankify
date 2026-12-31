"""BlenderReranker should order passages by their own PairRanker scores."""

import sys
import types

import numpy as np

from rankify.dataset.dataset import Answer, Context, Document, Question


def _install_llm_blender_stub():
    if "llm_blender" in sys.modules and hasattr(sys.modules.get("llm_blender.pair_ranker.config", None), "RankerConfig"):
        return
    root = types.ModuleType("llm_blender")
    gpt_eval = types.ModuleType("llm_blender.gpt_eval")
    utils = types.ModuleType("llm_blender.gpt_eval.utils")
    pair_ranker = types.ModuleType("llm_blender.pair_ranker")
    config = types.ModuleType("llm_blender.pair_ranker.config")
    config.RankerConfig = object
    root.Blender = object
    sys.modules.setdefault("llm_blender", root)
    sys.modules.setdefault("llm_blender.gpt_eval", gpt_eval)
    sys.modules.setdefault("llm_blender.gpt_eval.utils", utils)
    sys.modules.setdefault("llm_blender.pair_ranker", pair_ranker)
    sys.modules.setdefault("llm_blender.pair_ranker.config", config)


_install_llm_blender_stub()

from rankify.models.blender_reranker import BlenderReranker


class _Blender:
    def __init__(self, scores):
        self.scores = scores

    def rank(self, queries, candidates, return_scores=True, disable_tqdm=True):
        return self.scores


def _ranker(scores):
    ranker = BlenderReranker.__new__(BlenderReranker)
    ranker.blender = _Blender(scores)
    return ranker


def _document():
    return Document(
        question=Question("Which passage is relevant?"),
        answers=Answer([]),
        contexts=[
            Context(text="low", id=0),
            Context(text="high", id=1),
            Context(text="mid", id=2),
        ],
    )


def test_blender_orders_passages_by_their_own_scores():
    doc = _document()
    out = _ranker(np.array([[0.1, 0.9, 0.5]]))._rerank_document(doc)

    assert [(ctx.text, ctx.score) for ctx in out.reorder_contexts] == [
        ("high", 0.9),
        ("mid", 0.5),
        ("low", 0.1),
    ]
    assert [ctx.score for ctx in doc.contexts] == [None, None, None]


def test_blender_keeps_input_order_when_scores_tie():
    doc = _document()
    out = _ranker([[0.4, 0.4, 0.4]])._rerank_document(doc)

    assert [ctx.text for ctx in out.reorder_contexts] == ["low", "high", "mid"]
    assert [ctx.score for ctx in out.reorder_contexts] == [0.4, 0.4, 0.4]
