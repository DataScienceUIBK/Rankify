from unittest.mock import patch

import pytest
import torch
from transformers import BertTokenizer

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.monobert import MonoBERT


@pytest.mark.parametrize("labels", [1, 2, 3])
def test_monobert_batches_padded_pairs_and_ranks_across_batches(tmp_path, labels):
    vocab = tmp_path / "vocab.txt"
    vocab.write_text("[PAD]\n[UNK]\n[CLS]\n[SEP]\n[MASK]\nquery\n?\nword\n")
    tokenizer = BertTokenizer(vocab_file=str(vocab))
    sizes = []

    def classify(input_ids, token_type_ids, return_dict, attention_mask=None):
        sizes.append(len(input_ids))
        assert not return_dict
        if input_ids.eq(tokenizer.pad_token_id).any():
            assert torch.equal(attention_mask, input_ids.ne(tokenizer.pad_token_id))
        # Score by passage length, excluding the final separator.
        lengths = token_type_ids.sum(dim=1) - 1
        logits = torch.zeros(len(input_ids), labels)
        logits[:, -1] = lengths
        return (logits,)

    contexts = [
        Context(id=str(i), text="word " * n, score=10.0)
        for i, n in enumerate([2, 1, 3, 2, 4])
    ]
    doc = Document(Question("query?"), Answer([]), contexts)
    empty = Document(Question("query?"), Answer([]), [])
    with (
        patch.object(MonoBERT, "get_tokenizer", return_value=tokenizer),
        patch.object(MonoBERT, "get_model", return_value=classify),
        patch("torch.cuda.is_available", return_value=False),
    ):
        MonoBERT(batch_size=2).rank([doc, empty])

    assert sizes == [2, 2, 1]
    assert [ctx.id for ctx in doc.reorder_contexts] == ["4", "2", "0", "3", "1"]
    expected = torch.tensor([4.0, 3.0, 2.0, 2.0, 1.0])
    if labels > 1:
        expected = -torch.log1p((labels - 1) * torch.exp(-expected))
    assert [ctx.score for ctx in doc.reorder_contexts] == pytest.approx(
        expected.tolist(), abs=1e-7
    )
    assert all(ctx.score == 10.0 for ctx in contexts)
    assert empty.reorder_contexts == []


@pytest.mark.parametrize("batch_size", [0, -1])
def test_monobert_rejects_invalid_batch_size_before_loading(batch_size):
    with (
        patch.object(MonoBERT, "get_model") as load,
        patch.object(MonoBERT, "get_tokenizer"),
    ):
        with pytest.raises(ValueError, match="batch_size"):
            MonoBERT(batch_size=batch_size)
        load.assert_not_called()
