"""ListT5 writes the most relevant passage last, so the ranking must be read from the end. No model downloads."""

import re
from types import SimpleNamespace

import pytest
import torch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.listt5 import ListT5


class _Tokenizer:
    """Keeps the input texts, so that the stand-in model below can read them."""

    def __call__(self, texts, **kwargs):
        self.texts = texts
        ids = torch.zeros(len(texts), 4, dtype=torch.long)
        return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

    def batch_decode(self, sequences, skip_special_tokens=True):
        return [" ".join(str(i) for i in sequences[0])]


class _Model:
    """Writes the indexes in increasing order of relevance, like the ListT5 checkpoints."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def generate(self, **kwargs):
        relevance = {}
        for text in self.tokenizer.texts:
            index, value = re.search(r"Index: (\d+), Context: relevance (\d+)", text).groups()
            relevance[int(index)] = int(value)
        return SimpleNamespace(sequences=[sorted(relevance, key=relevance.get)])


def _rank(relevance, out_k=2):
    # Bypass __init__ so no weights are loaded
    reranker = ListT5.__new__(ListT5)
    reranker.use_gpu = False
    reranker.max_length = 128
    reranker.padding = "max_length"
    reranker.listwise_k = 5
    reranker.out_k = out_k
    reranker.tokenizer = _Tokenizer()
    reranker.model = _Model(reranker.tokenizer)

    contexts = [
        Context(text=f"relevance {value}", id=str(value), score=float(len(relevance) - i))
        for i, value in enumerate(relevance)
    ]
    document = Document(question=Question("q"), answers=Answer([]), contexts=contexts, id="q1")
    reranker.rank([document])
    return document


def _ids(document):
    return [int(c.id) for c in document.reorder_contexts]


@pytest.mark.parametrize("relevance", [[1, 2, 3, 4, 5], [5, 4, 3, 2, 1], [3, 1, 5, 2, 4]])
def test_most_relevant_passages_come_first(relevance):
    assert _ids(_rank(relevance))[:2] == [5, 4]


def test_out_k_keeps_the_most_relevant_passages():
    assert _ids(_rank([3, 1, 5, 2, 4], out_k=1)) == [5, 3, 1, 2, 4]
    assert _ids(_rank([3, 1, 5, 2, 4], out_k=5)) == [5, 4, 3, 2, 1]


def test_the_best_passages_of_every_chunk_come_before_the_rest():
    ranked = _ids(_rank([1, 2, 3, 4, 5, 10, 9, 8, 7, 6]))

    assert ranked == [5, 4, 10, 9, 1, 2, 3, 8, 7, 6]


def test_short_list_is_padded_and_keeps_every_passage_once():
    ranked = _ids(_rank([1, 3, 2]))

    assert ranked[0] == 3
    assert sorted(ranked) == [1, 2, 3]


def test_scores_descend_and_the_retrieval_order_is_kept():
    document = _rank([1, 2, 3, 4, 5])

    assert [c.score for c in document.reorder_contexts] == [5.0, 4.0, 3.0, 2.0, 1.0]
    assert [c.id for c in document.contexts] == ["1", "2", "3", "4", "5"]
    assert [c.score for c in document.contexts] == [5.0, 4.0, 3.0, 2.0, 1.0]
