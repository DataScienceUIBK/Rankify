"""The MS MARCO passage file has no header, so its first line is a passage."""

import types
from pathlib import Path

from .stubbed_import import import_with_stubs

RETRIEVERS = Path(__file__).resolve().parents[1] / "rankify" / "retrievers"


def _dense_retriever():
    """The dense retriever class, without pyserini."""
    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(RETRIEVERS)]
    stubs = {"rankify.retrievers": package}
    for name, attributes in {
        "pyserini": (),
        "pyserini.eval": (),
        "pyserini.eval.evaluate_dpr_retrieval": ("has_answers", "SimpleTokenizer"),
        "pyserini.search": (),
        "pyserini.search.faiss": ("FaissSearcher",),
    }.items():
        stubs[name] = types.ModuleType(name)
        for attribute in attributes:
            setattr(stubs[name], attribute, object)
    module = import_with_stubs(
        "rankify.retrievers.dense_retriever", RETRIEVERS / "dense_retriever.py", stubs
    )
    return module.DenseRetriever


def test_the_first_passage_is_loaded(tmp_path):
    corpus = "0\tfirst passage\t-\n1\tsecond passage\tA title\n"
    (tmp_path / "msmarco-passage-corpus.tsv").write_text(corpus, encoding="utf-8")
    cls = _dense_retriever()
    retriever = cls.__new__(cls)
    retriever.index_manager = types.SimpleNamespace(cache_dir=str(tmp_path))

    retriever._load_msmarco_corpus()

    assert retriever.corpus == {
        "0": {"text": "first passage", "title": "-"},
        "1": {"text": "second passage", "title": "A title"},
    }
