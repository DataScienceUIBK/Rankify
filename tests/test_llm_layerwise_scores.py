"""LLMLayerWiseRanker must read each score at the last real token of its pair."""

from dataclasses import dataclass
from typing import Optional, Tuple

import pytest
import torch
from transformers import BertTokenizerFast, GemmaConfig, GemmaForCausalLM, LlamaConfig, LlamaModel
from transformers.utils import ModelOutput

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.llm_layerwise_ranker import LLMLayerWiseRanker

QUERY = "query?"
PASSAGES = [
    "w1 w2",
    " ".join(f"w{i}" for i in range(30)),
    "w5",
    " ".join(f"w{i}" for i in range(12)),
    "w7 w8 w9",
]
CONFIG = dict(
    hidden_size=32,
    intermediate_size=64,
    num_hidden_layers=2,
    num_attention_heads=2,
    num_key_value_heads=2,
)


@pytest.fixture
def tokenizer(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "a", "b", ":", "?", "yes", "query", "judge"]
    vocab += [f"w{i}" for i in range(30)]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(vocab_file), bos_token="[CLS]", padding_side="right")


@dataclass
class LayerwiseOutput(ModelOutput):
    logits: Tuple[torch.Tensor] = None
    attention_masks: Optional[Tuple[torch.Tensor]] = None


class LayerwiseModel(torch.nn.Module):
    """Same output shape as the BGE layerwise rerankers: a (batch, seq_len) tensor per layer."""

    def __init__(self, vocab_size):
        super().__init__()
        self.model = LlamaModel(LlamaConfig(vocab_size=vocab_size, **CONFIG))
        self.head = torch.nn.Linear(CONFIG["hidden_size"], 1)

    def forward(self, input_ids, attention_mask, return_dict=True, cutoff_layers=None):
        hidden = self.model(
            input_ids, attention_mask=attention_mask, output_hidden_states=True
        ).hidden_states
        return LayerwiseOutput(logits=tuple(self.head(hidden[i]).squeeze(-1) for i in cutoff_layers))


class CompressingModel(torch.nn.Module):
    """Returns a shorter sequence with its own masks, like bge-reranker-v2.5-gemma2-lightweight."""

    def forward(self, input_ids, attention_mask, return_dict=True, **kwargs):
        self.kwargs = kwargs
        lengths = attention_mask.sum(dim=1) // 2
        positions = torch.arange(int(lengths.max()) + 1).expand(len(lengths), -1)
        return LayerwiseOutput(
            logits=(positions.float(),),
            attention_masks=((positions < lengths[:, None]).long(),),
        )


def _ranker(tokenizer, model, params=None):
    ranker = LLMLayerWiseRanker.__new__(LLMLayerWiseRanker)
    ranker.tokenizer = tokenizer
    ranker.model = model.eval()
    ranker.device = "cpu"
    ranker.batch_size = 3
    ranker.max_sequence_length = 64
    ranker.prompt = "judge"
    ranker.params = params or {}
    return ranker


def _token_ids(tokenizer, passage):
    text = f"A: {QUERY} B: {passage} judge"
    ids = [tokenizer.bos_token_id] + tokenizer(text, add_special_tokens=False)["input_ids"]
    return torch.tensor([ids])


def _check(ranker, expected):
    document = Document(
        Question(QUERY), Answer([]), [Context(id=str(i), text=t) for i, t in enumerate(PASSAGES)]
    )
    ranker.rank([document])

    scores = {int(c.id): c.score for c in document.reorder_contexts}
    assert [scores[i] for i in range(len(PASSAGES))] == pytest.approx(expected, abs=1e-5)
    order = sorted(range(len(PASSAGES)), key=lambda i: expected[i], reverse=True)
    assert [int(c.id) for c in document.reorder_contexts] == order
    assert ranker.score(QUERY, PASSAGES[0]) == pytest.approx(expected[0], abs=1e-5)


@torch.no_grad()
def test_layerwise_scores_ignore_padding(tokenizer):
    torch.manual_seed(0)
    model = LayerwiseModel(len(tokenizer)).eval()

    expected = []
    for passage in PASSAGES:
        ids = _token_ids(tokenizer, passage)
        expected.append(model(ids, torch.ones_like(ids), cutoff_layers=[2]).logits[0][0, -1].item())

    _check(_ranker(tokenizer, model, {"cutoff_layers": [2]}), expected)


@torch.no_grad()
def test_causal_lm_scores_are_the_yes_logit(tokenizer):
    torch.manual_seed(0)
    model = GemmaForCausalLM(GemmaConfig(vocab_size=len(tokenizer), head_dim=16, **CONFIG)).eval()
    yes_id = tokenizer.convert_tokens_to_ids("yes")

    expected = [
        model(_token_ids(tokenizer, passage)).logits[0, -1, yes_id].item() for passage in PASSAGES
    ]

    _check(_ranker(tokenizer, model), expected)


def test_compressed_scores_use_the_returned_masks(tokenizer):
    model = CompressingModel()
    params = {"cutoff_layers": [28], "compress_ratio": 2, "compress_layer": [24, 40]}
    ranker = _ranker(tokenizer, model, params)

    expected = [_token_ids(tokenizer, passage).shape[1] // 2 - 1 for passage in PASSAGES]
    _check(ranker, expected)

    # "[CLS] a : query ?" comes before the passage, and "judge" after it.
    assert model.kwargs["query_lengths"] == [5]
    assert model.kwargs["prompt_lengths"] == [1]
    assert "query_lengths" not in ranker.params
