"""Regression test: Contriever passage embeddings must not include padding."""

import importlib.util
import sys
import types
from pathlib import Path
from unittest import mock

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from rankify.utils.retrievers.contriever.contriever import Contriever

ROOT = Path(__file__).resolve().parents[1]

SHORT = ("short", "w1 w2")
LONG = ("long", " ".join(f"w{i}" for i in range(40)))


@pytest.fixture
def format_converters():
    # The indexing and retrievers packages import optional backends (Pyserini).
    # Stub the packages and load format_converters.py directly.
    retrievers = types.ModuleType("rankify.retrievers")
    retrievers.__path__ = [str(ROOT / "rankify" / "retrievers")]
    with mock.patch.dict(sys.modules, {"rankify.retrievers": retrievers}):
        spec = importlib.util.spec_from_file_location(
            "format_converters_under_test",
            ROOT / "rankify" / "indexing" / "format_converters.py",
        )
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        yield module


@pytest.fixture
def tokenizer(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"] + [f"w{i}" for i in range(40)]
    vocab_file = tmp_path / "vocab.txt"
    vocab_file.write_text("\n".join(vocab), encoding="utf-8")
    return BertTokenizerFast(vocab_file=str(vocab_file))


@pytest.fixture
def query_encoder(tokenizer):
    # Tiny random weights, so nothing is downloaded.
    torch.manual_seed(0)
    config = BertConfig(
        vocab_size=len(tokenizer),
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
    )
    return Contriever(config).eval()


@pytest.fixture
def passage_encoder(query_encoder):
    # The indexer loads the same weights with AutoModel, i.e. a plain BertModel.
    model = BertModel(query_encoder.config, add_pooling_layer=False)
    model.load_state_dict(query_encoder.state_dict())
    return model.eval()


def test_passage_embedding_does_not_depend_on_its_batch(format_converters, tokenizer, passage_encoder):
    encode = format_converters.encode_contriever_chunk

    _, alone = encode([SHORT], tokenizer, passage_encoder, batch_size=2, device="cpu")
    ids, batched = encode([SHORT, LONG], tokenizer, passage_encoder, batch_size=2, device="cpu")

    assert ids == ["short", "long"]
    np.testing.assert_allclose(batched[0], alone[0], atol=1e-5)


def test_passage_embeddings_match_the_query_encoder(
    format_converters, tokenizer, passage_encoder, query_encoder
):
    _, passages = format_converters.encode_contriever_chunk(
        [SHORT, LONG], tokenizer, passage_encoder, batch_size=2, device="cpu"
    )

    inputs = tokenizer([SHORT[1], LONG[1]], return_tensors="pt", padding=True)
    with torch.no_grad():
        expected = query_encoder(**inputs).numpy()

    np.testing.assert_allclose(passages, expected, atol=1e-5)
