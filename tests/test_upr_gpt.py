"""GPT passage reranking only needs loss for the question and optional EOS."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch.nn import functional as F

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.upr import UPR


@pytest.mark.parametrize("include_eos", [False, True])
def test_gpt_loss_skips_passage_and_padding(include_eos):
    passages = {"short": [1], "long": [2, 3, 4, 5], "last": [6, 7]}
    contexts = [Context(id=i, text=text) for i, text in enumerate(passages)]
    doc = Document(Question("query?"), Answer([]), contexts)

    def tokenize(text, **kwargs):
        if text == "query?":
            return SimpleNamespace(input_ids=[8, 9])
        ids = next(ids for key, ids in passages.items() if key in text)
        return SimpleNamespace(input_ids=ids)

    targets = [8, 9, 10] if include_eos else [8, 9]
    length = 4 + len(targets)
    logits = torch.randn(3, length, 11, generator=torch.Generator().manual_seed(7))
    expected = []
    for i, passage in enumerate(passages.values()):
        positions = torch.arange(len(targets)) + len(passage) - 1
        expected.append(
            logits[i, positions]
            .log_softmax(-1)[range(len(targets)), targets]
            .sum()
            .item()
        )

    with patch.object(UPR, "_load"):
        ranker = UPR(
            model_name="gpt2",
            shard_size=2,
            use_gpu=False,
            include_eos_token=include_eos,
        )
    ranker.tokenizer = tokenize
    ranker.tokenizer.pad_token_id = 0
    ranker.tokenizer.eos_token_id = 10
    outputs = iter(logits.split(2))
    ranker.model = lambda input_ids: SimpleNamespace(logits=next(outputs))

    with patch.object(F, "cross_entropy", wraps=F.cross_entropy) as loss:
        ranker.rank([doc])

    order = sorted(range(3), key=expected.__getitem__, reverse=True)
    assert [c.id for c in doc.reorder_contexts] == order
    assert [c.score for c in doc.reorder_contexts] == pytest.approx(
        [expected[i] for i in order]
    )
    assert [call.args[0].shape[0] for call in loss.call_args_list] == [
        2 * len(targets),
        len(targets),
    ]
