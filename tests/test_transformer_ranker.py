"""TransformerRanker should preserve one score per passage for every batch size."""

from types import SimpleNamespace

import pytest
import torch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.transformer_ranker import TransformerRanker


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("batch_size", [1, 2, 3])
def test_rank_preserves_single_label_scores(dtype, batch_size):
    ranker = TransformerRanker.__new__(TransformerRanker)
    ranker.batch_size = batch_size
    ranker.tokenize = lambda pairs: {"values": [float(text) for _, text in pairs]}
    ranker.model = lambda values: SimpleNamespace(
        logits=torch.tensor(values, dtype=dtype).unsqueeze(-1)
    )
    contexts = [Context(text=text) for text in ("-1.5", "2.0", "0.25")]
    doc = Document(Question("query"), Answer([]), contexts)

    ranker.rank([doc])

    assert [(ctx.text, ctx.score) for ctx in doc.reorder_contexts] == [
        ("2.0", 2.0),
        ("0.25", 0.25),
        ("-1.5", -1.5),
    ]
    assert all(isinstance(ctx.score, float) for ctx in doc.reorder_contexts)
    assert all(ctx.score is None for ctx in contexts)
