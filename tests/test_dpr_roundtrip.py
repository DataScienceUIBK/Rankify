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


@pytest.fixture
def dataset_with_passages(tmp_path):
    passages = tmp_path / "passages.tsv"
    passages.write_text("id\ttext\ttitle\n1\tone\tA\n2\ttwo\tB\n", encoding="utf-8")
    dataset = Dataset("bm25", "example")
    dataset.PASSAGES_FILE = str(passages)
    return dataset


@pytest.mark.parametrize("first_id,second_id", [("1", 2), (1, "2")])
def test_restore_passages_for_both_rankings(tmp_path, dataset_with_passages, first_id, second_id):
    path = tmp_path / "run.jsonl"
    first = Context(id=first_id, score=0.9)
    second = Context(id=second_id, score=0.8)
    doc = Document(Question("q"), Answer(["a"]), [first, second])
    doc.reorder_contexts = [second, first]
    Dataset.save_documents([doc], str(path), save_reranked=True)

    # At depth one, the reranked passage isn't in the retrieved list.
    dataset = dataset_with_passages
    dataset.documents = Dataset.load_dataset(path, n_docs=1)
    dataset.update_contexts_from_passages()

    (loaded,) = dataset.documents
    (retrieved,) = loaded.contexts
    (reranked,) = loaded.reorder_contexts
    assert (retrieved.id, retrieved.score, retrieved.text, retrieved.title) == (first_id, 0.9, "one", "A")
    assert (reranked.id, reranked.score, reranked.text, reranked.title) == (second_id, 0.8, "two", "B")


def test_restore_passages_leaves_unmatched_contexts_intact(dataset_with_passages):
    contexts = [Context(id=key, text="keep", title="title") for key in (None, "doc-1", "9")]
    dataset = dataset_with_passages
    dataset.documents = [Document(Question("q"), Answer(["a"]), contexts)]
    dataset.update_contexts_from_passages()
    assert [(ctx.text, ctx.title) for ctx in contexts] == [("keep", "title")] * 3
