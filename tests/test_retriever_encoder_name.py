import ast
import importlib
import pickle
import sys
import types
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from transformers import AutoTokenizer, BertConfig, BertModel, BertTokenizerFast

from rankify.dataset.dataset import Answer, Document, Question

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(ROOT / "rankify" / "retrievers")]
    evaluate = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
    evaluate.has_answers = lambda *args: False
    evaluate.SimpleTokenizer = object
    stubs = {
        "pyserini": types.ModuleType("pyserini"),
        "pyserini.eval": types.ModuleType("pyserini.eval"),
        "pyserini.eval.evaluate_dpr_retrieval": evaluate,
        "rankify.retrievers": package,
    }

    # Load the unified Retriever and the real BGE retriever; other backends need
    # optional dependencies such as Pyserini.
    tree = ast.parse((ROOT / "rankify" / "retrievers" / "retriever.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.ImportFrom) and node.level == 1 and node.module not in ("bge_retriever", "base_retriever"):
            stub = types.ModuleType(f"rankify.retrievers.{node.module}")
            for alias in node.names:
                setattr(stub, alias.name, lambda **kwargs: kwargs)
            stubs[stub.__name__] = stub

    for name in [n for n in sys.modules if n.startswith("rankify.retrievers.")]:
        monkeypatch.delitem(sys.modules, name)
    for name, module in stubs.items():
        monkeypatch.setitem(sys.modules, name, module)
    retriever = importlib.import_module("rankify.retrievers.retriever")
    bge = importlib.import_module("rankify.retrievers.bge_retriever")

    checkpoint = tmp_path / "custom-bge"
    checkpoint.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "paris", "tokyo"]
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")
    BertTokenizerFast(vocab_file=str(tmp_path / "vocab.txt")).save_pretrained(checkpoint)
    torch.manual_seed(0)
    model = BertModel(BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1,
                                 num_attention_heads=2, intermediate_size=32)).eval()
    model.save_pretrained(checkpoint)

    loaded = []

    def load_model(name, *args, **kwargs):
        loaded.append(("model", name))
        return BertModel.from_pretrained(checkpoint)

    def load_tokenizer(name, *args, **kwargs):
        loaded.append(("tokenizer", name))
        return AutoTokenizer.from_pretrained(checkpoint)

    monkeypatch.setattr(bge, "AutoModel", types.SimpleNamespace(from_pretrained=load_model))
    monkeypatch.setattr(bge, "AutoTokenizer", types.SimpleNamespace(from_pretrained=load_tokenizer))

    index = tmp_path / "index"
    index.mkdir()
    embeddings = []
    tokenizer = AutoTokenizer.from_pretrained(checkpoint)
    with torch.no_grad():
        for word in ["paris", "tokyo"]:
            vector = model(**tokenizer(word, return_tensors="pt")).last_hidden_state[0, 0]
            embeddings.append(torch.nn.functional.normalize(vector, dim=0).numpy())
    with h5py.File(index / "bge_embeddings.h5", "w") as f:
        f["embeddings"] = np.stack(embeddings).astype(np.float32)
    with open(index / "bge_doc_ids.pkl", "wb") as f:
        pickle.dump(["1", "2"], f)
    (index / "passages.tsv").write_text("1\tParis\tFrance\n2\tTokyo\tJapan\n", encoding="utf-8")

    yield retriever.Retriever, index, str(checkpoint), loaded

    for name in [n for n in sys.modules if n.startswith("rankify.retrievers.")]:
        del sys.modules[name]


def test_encoder_name_selects_bge_model(setup):
    Retriever, index, checkpoint, loaded = setup
    retriever = Retriever(method="bge", n_docs=1, index_type="custom", index_folder=str(index),
                          encoder_name=checkpoint, device="cpu")
    document = Document(Question("paris"), Answer([]), [])
    result = retriever.retrieve([document])

    assert retriever.retriever.model_name == checkpoint
    assert loaded == [("model", checkpoint), ("tokenizer", checkpoint)]
    assert result[0].contexts[0].title == "France"


def test_bge_default_model_is_unchanged(setup):
    Retriever, index, _, loaded = setup
    Retriever(method="bge", index_type="custom", index_folder=str(index), device="cpu")
    assert loaded == [("model", "BAAI/bge-large-en-v1.5"), ("tokenizer", "BAAI/bge-large-en-v1.5")]


@pytest.mark.parametrize("method", ["colbert", "contriever", "hyde"])
def test_other_retrievers_receive_encoder_name(setup, method):
    Retriever, _, _, _ = setup
    retriever = Retriever(method=method, encoder_name="custom/model")
    assert retriever.retriever["model"] == "custom/model"
