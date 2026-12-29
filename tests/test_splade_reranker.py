"""SPLADE should score each batch without retaining full vocabulary vectors."""

import weakref

import pytest
import torch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.splade_reranker import SpladeReranker


@pytest.mark.parametrize(
    "batch_size, expected_sizes", [(1, [1] * 5), (2, [2, 2, 1]), (5, [5])]
)
def test_splade_scores_and_releases_batches(batch_size, expected_sizes):
    ranker = SpladeReranker.__new__(SpladeReranker)
    ranker.batch_size = batch_size
    ranker.query_max_length = 16
    ranker.document_max_length = 32
    batches = []
    sizes = []
    queries = []

    def encode(texts, max_length):
        if max_length == ranker.query_max_length:
            queries.append(texts)
            return torch.tensor([[1.0, 2.0]])
        # A previous batch must not be kept alive by the list of results.
        assert all(ref() is None for ref in batches)
        sizes.append(len(texts))
        vectors = torch.tensor([[float(text), 1.0] for text in texts])
        batches.append(weakref.ref(vectors))
        return vectors

    ranker._compute_vector = encode
    contexts = [
        Context(id=str(i), text=t) for i, t in enumerate(["1", "3", "2", "3", "0"])
    ]
    doc = Document(Question("query"), Answer([]), contexts)
    ranker.rank([doc])

    assert queries == [[doc.question.question]]
    assert sizes == expected_sizes
    assert [(c.id, c.score) for c in doc.reorder_contexts] == [
        ("1", 5.0),
        ("3", 5.0),
        ("2", 4.0),
        ("0", 3.0),
        ("4", 2.0),
    ]
    assert all(c.score is None for c in contexts)
