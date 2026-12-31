"""BM25 contexts keep the ids of the indexed corpus."""

import json
import types
from pathlib import Path

import pytest

from .stubbed_import import import_with_stubs

RETRIEVERS = Path(__file__).resolve().parents[1] / "rankify" / "retrievers"


def _bm25_retriever():
    """The BM25 retriever class, without pyserini."""
    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(RETRIEVERS)]
    stubs = {"rankify.retrievers": package}
    for name, attributes in {
        "pyserini": {},
        "pyserini.eval": {},
        "pyserini.eval.evaluate_dpr_retrieval": {
            "has_answers": lambda *args: False,
            "SimpleTokenizer": object,
        },
        "pyserini.search": {},
        "pyserini.search.lucene": {"LuceneSearcher": object},
    }.items():
        stubs[name] = types.ModuleType(name)
        stubs[name].__dict__.update(attributes)
    module = import_with_stubs(
        "rankify.retrievers.bm25_retriever", RETRIEVERS / "bm25_retriever.py", stubs
    )
    return module.BM25Retriever


@pytest.mark.parametrize("docid", ["1", "2", "doc-a"])
def test_context_id_is_the_corpus_id(tmp_path, docid):
    # What LuceneIndexer writes next to the index for the ids "1", "2", "doc-a".
    (tmp_path / "id_mapping.json").write_text(
        json.dumps({"1": 0, "2": 1, "doc-a": 2}), encoding="utf-8"
    )
    cls = _bm25_retriever()
    retriever = cls.__new__(cls)
    retriever.index_path = str(tmp_path)
    retriever.tokenizer = None
    raw = json.dumps({"id": docid, "contents": "title\ntext"})
    retriever.searcher = types.SimpleNamespace(
        doc=lambda _: types.SimpleNamespace(raw=lambda: raw)
    )
    retriever.rev_id_mapping = retriever._load_reverse_mapping()
    document = types.SimpleNamespace(answers=types.SimpleNamespace(answers=[]))

    context = retriever._create_context_from_hit(
        types.SimpleNamespace(docid=docid, score=1.0), document
    )

    assert context.id == docid
