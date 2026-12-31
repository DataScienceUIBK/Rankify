"""PRPReranker must rank passages that need more than max_pairs comparisons. No model downloads."""

import random
from unittest.mock import patch

import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.prp_reranker import PRPReranker


def _rank(relevance, **kwargs):
    """Rank passages with a judge that always prefers the higher relevance.

    Returns the relevance values in their new order and the number of comparisons.
    """
    reranker = PRPReranker(method="prp-api", model_name="fake", **kwargs)
    contexts = [Context(text=str(value), id=str(i)) for i, value in enumerate(relevance)]
    document = Document(question=Question("q"), answers=Answer([]), contexts=contexts, id="q1")
    with patch.object(reranker, "_compare", side_effect=lambda query, a, b: int(a) > int(b)) as compare:
        reranker.rank([document])
    return [int(context.text) for context in document.reorder_contexts], compare.call_count


@pytest.mark.parametrize("n, passes, comparisons", [(11, 10, 55), (20, 6, 100), (50, 2, 100), (100, 1, 100)])
def test_each_full_pass_fills_the_next_rank(n, passes, comparisons):
    # Worst case: the most relevant passages come last
    ranked, calls = _rank(range(n))

    assert ranked[:passes] == list(range(n))[::-1][:passes]
    assert sorted(ranked) == list(range(n))
    assert calls == comparisons


def test_same_order_on_every_run():
    relevance = random.Random(0).sample(range(50), 50)

    assert _rank(relevance)[0] == _rank(relevance)[0]


def test_passages_beyond_the_budget_keep_their_place():
    ranked, calls = _rank([3, 1, 2, 5, 4, 9], max_pairs=3)

    assert ranked == [5, 3, 1, 2, 4, 9]
    assert calls == 3


@pytest.mark.parametrize("n, kwargs", [(10, {}), (12, {"max_pairs": None}), (12, {"max_pairs": 132})])
def test_all_pairs_are_compared_when_they_fit(n, kwargs):
    ranked, calls = _rank(range(n), **kwargs)

    assert ranked == list(range(n))[::-1]
    assert calls == n * (n - 1)
