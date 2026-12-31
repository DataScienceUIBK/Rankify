import importlib
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from transformers import BertConfig, BertModel, BertTokenizerFast

from rankify.dataset.dataset import Answer, Document, Question

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def diver(tmp_path, monkeypatch):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "paris", "tokyo", "piano", "guitar"]
    checkpoint = tmp_path / "checkpoint"
    checkpoint.mkdir()
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    tokenizer = BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt"), model_max_length=512)
    tokenizer.save_pretrained(checkpoint)
    torch.manual_seed(0)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    ).save_pretrained(checkpoint)

    evaluate = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
    evaluate.has_answers = lambda text, answers, tokenizer: False
    evaluate.SimpleTokenizer = object
    pairwise = types.ModuleType("torchmetrics.functional.pairwise")
    pairwise.pairwise_cosine_similarity = lambda a, b: a @ b.T
    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(ROOT / "rankify" / "retrievers")]
    stubs = {
        "pyserini": types.ModuleType("pyserini"),
        "pyserini.eval": types.ModuleType("pyserini.eval"),
        "pyserini.eval.evaluate_dpr_retrieval": evaluate,
        "torchmetrics": types.ModuleType("torchmetrics"),
        "torchmetrics.functional": types.ModuleType("torchmetrics.functional"),
        "torchmetrics.functional.pairwise": pairwise,
        "rankify.retrievers": package,
    }
    for name in [name for name in sys.modules if name.startswith("rankify.retrievers.")]:
        monkeypatch.delitem(sys.modules, name)
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    module = importlib.import_module("rankify.retrievers.diver_dense_retriever")

    count = 0

    def run(text, query, **kwargs):
        nonlocal count
        count += 1
        corpus = tmp_path / "corpus.jsonl"
        corpus.write_text(json.dumps({"id": "d1", "text": text}) + "\n", encoding="utf-8")
        retriever = module.DiverDenseRetriever(
            corpus_path=str(corpus),
            model_id="contriever",
            checkpoint=str(checkpoint),
            cache_dir=str(tmp_path / f"cache-{count}"),
            device="cpu",
            n_docs=1,
            **kwargs,
        )
        lengths = []
        retriever.model.register_forward_pre_hook(
            lambda model, args, kw: lengths.append(kw["input_ids"].shape[1]), with_kwargs=True
        )
        document = Document(question=Question(query), answers=Answer([]), contexts=[])
        score = retriever.retrieve([document])[0].contexts[0].score
        return retriever.doc_emb.copy(), score, lengths

    yield run
    for name in [name for name in sys.modules if name.startswith("rankify.retrievers.")]:
        del sys.modules[name]


def test_contriever_uses_doc_max_length(diver):
    truncated, _, _ = diver("paris tokyo piano guitar paris tokyo", "paris", doc_max_length=4)
    prefix, _, _ = diver("paris tokyo", "paris", doc_max_length=4)
    np.testing.assert_allclose(truncated, prefix, atol=1e-6)


def test_contriever_uses_query_max_length(diver):
    _, _, lengths = diver("paris", "paris tokyo piano guitar paris tokyo", query_max_length=4)
    assert lengths == [4]


def test_contriever_default_still_respects_tokenizer_limit(diver):
    long_text = " ".join(["paris"] * 600)
    _, _, lengths = diver(long_text, long_text)
    assert lengths == [512]
