"""T5 UPR needs teacher-forced logits, but no training loss or decode cache."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import T5Config, T5ForConditionalGeneration

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.upr import UPR


@pytest.mark.parametrize("shard_size", [2, 3])
def test_t5_scoring_matches_labels_without_training_outputs(shard_size):
    config = T5Config(
        vocab_size=16,
        d_model=8,
        d_ff=16,
        d_kv=4,
        num_layers=1,
        num_heads=2,
        decoder_start_token_id=3,
        pad_token_id=0,
        eos_token_id=1,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(7)
        model = T5ForConditionalGeneration(config).eval()
    passages = torch.tensor([[4, 1, 0], [5, 6, 1], [7, 1, 0]])
    mask = passages.ne(0).long()
    question = torch.tensor([[8, 9, 1]])
    labels = question.repeat(3, 1)
    with torch.no_grad():
        logits = model(input_ids=passages, attention_mask=mask, labels=labels).logits
        scores = logits.log_softmax(-1).gather(-1, labels.unsqueeze(-1)).sum((1, 2))

    def tokenize(text, **kwargs):
        if text == "query?":
            return SimpleNamespace(input_ids=question)
        return SimpleNamespace(input_ids=passages, attention_mask=mask)

    contexts = [Context(id=i, text=str(i)) for i in range(3)]
    doc = Document(Question("query?"), Answer([]), contexts)
    with patch.object(UPR, "_load"):
        ranker = UPR(model_name="t5-small", shard_size=shard_size, use_gpu=False)
    ranker.tokenizer = tokenize
    ranker.model = model
    outputs = []
    with model.register_forward_hook(lambda _, args, out: outputs.append(out)):
        ranker.rank([doc])

    order = scores.argsort(descending=True).tolist()
    assert [c.id for c in doc.reorder_contexts] == order
    assert [c.score for c in doc.reorder_contexts] == pytest.approx(
        scores[order].tolist()
    )
    assert len(outputs) == (len(contexts) + shard_size - 1) // shard_size
    assert all(out.loss is None and out.past_key_values is None for out in outputs)
