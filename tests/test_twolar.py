from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import BatchEncoding

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.twolar import TWOLAR


def test_twolar_batches_before_tokenization_and_ranks_globally():
    contexts = [Context(id=i, text=str(i), score=10.0) for i in range(5)]
    doc = Document(question=Question("query?"), answers=Answer([]), contexts=contexts)
    empty = Document(question=Question("empty?"), answers=Answer([]), contexts=[])

    def tokenize(prompts, **kwargs):
        assert 0 < len(prompts) <= 2
        ids = torch.arange(len(prompts)).view(-1, 1)
        return BatchEncoding({"input_ids": ids, "attention_mask": torch.ones_like(ids)})

    with (
        patch("rankify.models.twolar.AutoTokenizer.from_pretrained") as tokenizer,
        patch("rankify.models.twolar.AutoModelForSeq2SeqLM.from_pretrained") as model,
        patch("torch.cuda.is_available", return_value=False),
    ):
        tokenizer.return_value.side_effect = tokenize
        network = model.return_value.to.return_value
        network.config.decoder_start_token_id = 0
        logits = torch.zeros(5, 1, 6137)
        logits[:, 0, 1176] = torch.tensor([2, 4, 1, 4, 5])
        network.side_effect = [
            SimpleNamespace(logits=batch) for batch in logits.split(2)
        ]
        TWOLAR(batch_size=2).rank([doc, empty])

    prompts = [f"Query: query? Document: {ctx.text} Relevant: " for ctx in contexts]
    assert [call.args[0] for call in tokenizer.return_value.call_args_list] == [
        prompts[:2],
        prompts[2:4],
        prompts[4:],
    ]
    assert [call.kwargs["input_ids"].size(0) for call in network.call_args_list] == [
        2,
        2,
        1,
    ]
    assert empty.reorder_contexts == []
    assert [(ctx.id, ctx.score) for ctx in doc.reorder_contexts] == [
        (4, 5),
        (1, 4),
        (3, 4),
        (0, 2),
        (2, 1),
    ]
    assert [ctx.score for ctx in doc.contexts] == [10.0] * 5


@pytest.mark.parametrize("batch_size", [0, -1])
def test_twolar_rejects_invalid_batch_size_before_loading_model(batch_size):
    with (
        patch("rankify.models.twolar.AutoModelForSeq2SeqLM.from_pretrained") as model,
        patch("rankify.models.twolar.AutoTokenizer.from_pretrained"),
        pytest.raises(ValueError, match="batch_size"),
    ):
        TWOLAR(batch_size=batch_size)
    model.assert_not_called()
