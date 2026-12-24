"""DPR exports should preserve the inputs to retrieval and reranking evaluation."""

import json

import pytest

from rankify.dataset.dataset import Answer, Context, Dataset, Document, Question
from rankify.metrics.retriever_metrics import RetrieverMetrics


@pytest.mark.parametrize("suffix", [".json", ".jsonl"])
@pytest.mark.parametrize("writer", ["save_dataset", "save_documents"])
def test_dpr_roundtrip_preserves_evaluation(tmp_path, writer, suffix):
    path = tmp_path / ("run" + suffix)
    dataset = Dataset("bm25", "example")
    dataset.documents = []
    for query_id in (0, "q2"):
        miss = Context(id="miss", text="London", has_answer=False, score=2.0)
        hit = Context(id="hit", text="Paris", has_answer=True, score=1.0)
        doc = Document(Question("Capital of France?"), Answer(["Paris"]), [miss, hit], id=query_id)
        doc.reorder_contexts = [hit, miss]
        dataset.documents.append(doc)

    if writer == "save_dataset":
        dataset.save_dataset(str(path), save_reranked=True, save_text=True)
    else:
        Dataset.save_documents(dataset.documents, str(path), save_reranked=True, save_text=True)

    loaded = Dataset.load_dataset(path, n_docs=1)
    assert [doc.id for doc in loaded] == ["0", "q2"]
    assert [ctx.id for ctx in loaded[0].contexts] == ["miss"]
    assert [ctx.id for ctx in loaded[0].reorder_contexts] == ["hit"]
    assert loaded[0].reorder_contexts[0].text == "Paris"
    metrics = RetrieverMetrics(loaded)
    assert metrics.top_k_accuracy(1) == 0
    assert metrics.top_k_accuracy(1, use_reordered=True) == 100


def test_optional_fields_and_blank_jsonl_lines(tmp_path):
    path = tmp_path / "run.jsonl"
    doc = Document(Question("q"), Answer(["a"]), [])
    dataset = Dataset("bm25", "example")
    dataset.documents = [doc]
    dataset.save_dataset(str(path), save_reranked=True)
    entry = json.loads(path.read_text(encoding="utf-8"))
    assert "query_id" not in entry
    assert "reranked_ctxs" not in entry

    rows = [entry, dict(entry, reranked_ctxs=[])]
    path.write_text("\n\n".join(map(json.dumps, rows)), encoding="utf-8")
    original, empty = Dataset.load_dataset(path)
    assert original.reorder_contexts is None
    assert empty.reorder_contexts == []


def test_default_export_omits_reranking_and_text(tmp_path):
    path = tmp_path / "run.json"
    doc = Document(Question("q"), Answer(["a"]), [Context(id="1", text="passage")])
    doc.reorder_contexts = doc.contexts
    Dataset.save_documents([doc], str(path))

    (entry,) = json.loads(path.read_text(encoding="utf-8"))
    assert "reranked_ctxs" not in entry
    assert "text" not in entry["ctxs"][0]
    assert Dataset.load_dataset(str(path))[0].reorder_contexts is None
