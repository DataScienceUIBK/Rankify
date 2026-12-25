from types import SimpleNamespace

import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models import incontext_reranker as icr_mod
from rankify.models.incontext_reranker import InContextReranker


def _make_stub_icr(window_size=10, stride=10, reverse_doc_order=False):
    icr = InContextReranker.__new__(InContextReranker)
    icr.sliding_window_size = window_size
    icr.sliding_window_stride = stride
    icr.reverse_doc_order = reverse_doc_order
    return icr


def _patch_model_loading(monkeypatch):
    class _FakeLLM:
        def __init__(self):
            self.config = SimpleNamespace(num_hidden_layers=2, eos_token_id=0, pad_token_id=None)

    monkeypatch.setattr(
        icr_mod.transformers.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda model_name: object()),
    )
    monkeypatch.setattr(
        icr_mod.LlamaForCausalLM,
        "from_pretrained",
        staticmethod(lambda model_name, **kwargs: _FakeLLM()),
    )


def _docs(count, prefix="passage"):
    return [Context(id=f"c{i}", text=f"{prefix} number {i}", score=0.1) for i in range(count)]


def test_rank_passes_space_joined_strings_and_truncates_to_300_words():
    icr = _make_stub_icr()
    seen_windows = []

    def fake_get_sorted(query, docs, return_per_doc_results=False, order="desc"):
        seen_windows.append(docs)
        n = len(docs)
        return (list(range(n)), [float(i) for i in range(n)]), None

    icr.get_sorted_docs = fake_get_sorted
    long_text = " ".join(f"w{i}" for i in range(350))
    doc = Document(
        question=Question("What causes rain?"),
        answers=Answer(["condensation"]),
        contexts=[
            Context(id="c0", text="Water vapor condenses into clouds.", score=0.5),
            Context(id="c1", text=long_text, score=0.2),
        ],
    )

    icr.rank([doc])

    assert len(seen_windows) == 1
    assert all(isinstance(passage, str) for passage in seen_windows[0])
    assert "Water vapor condenses into clouds." in seen_windows[0]
    truncated = next(p for p in seen_windows[0] if p.startswith("w0 "))
    assert truncated == " ".join(f"w{i}" for i in range(300))


def test_rank_handles_none_context_text_and_empty_contexts():
    icr = _make_stub_icr()
    calls = []

    def fake_get_sorted(query, docs, return_per_doc_results=False, order="desc"):
        calls.append(docs)
        return (list(range(len(docs))), [1.0] * len(docs)), None

    icr.get_sorted_docs = fake_get_sorted

    empty_doc = Document(question=Question("Empty?"), answers=Answer([]), contexts=[])
    icr.rank([empty_doc])
    assert empty_doc.reorder_contexts == []
    assert calls == []

    none_text_doc = Document(
        question=Question("Null text?"),
        answers=Answer([]),
        contexts=[Context(id="c0", text=None, score=0.2)],
    )
    icr.rank([none_text_doc])
    assert calls == [[""]]
    assert [c.id for c in none_text_doc.reorder_contexts] == ["c0"]


def test_init_accepts_none_and_negative_window_and_rejects_zero(monkeypatch):
    _patch_model_loading(monkeypatch)

    icr_none = InContextReranker(
        model_name="meta-llama/Meta-Llama-3.1-8B-Instruct",
        use_fa2=False,
        sliding_window_size=None,
    )
    assert icr_none.sliding_window_size is None
    assert icr_none.sliding_window_stride is None

    icr_neg = InContextReranker(
        model_name="meta-llama/Meta-Llama-3.1-8B-Instruct",
        use_fa2=False,
        sliding_window_size=-1,
    )
    assert icr_neg.sliding_window_size == -1
    assert icr_neg.sliding_window_stride == -1

    with pytest.raises(ValueError, match="sliding_window_size"):
        InContextReranker(
            model_name="meta-llama/Meta-Llama-3.1-8B-Instruct",
            use_fa2=False,
            sliding_window_size=0,
        )


@pytest.mark.parametrize("window_size", [None, -1])
def test_rerank_does_not_mutate_window_size_across_documents(window_size):
    icr = _make_stub_icr(window_size=window_size, stride=window_size)
    window_lengths = []

    def fake_get_sorted(query, docs, return_per_doc_results=False, order="desc"):
        window_lengths.append(len(docs))
        n = len(docs)
        # Prefer the last item in the input window (highest score).
        return (list(range(n)), [float(i + 1) for i in range(n)]), None

    icr.get_sorted_docs = fake_get_sorted
    doc_short = Document(question=Question("Q1?"), answers=Answer([]), contexts=_docs(3))
    doc_long = Document(question=Question("Q2?"), answers=Answer([]), contexts=_docs(5))

    icr.rank([doc_short, doc_long])

    assert window_lengths == [3, 5]
    assert icr.sliding_window_size == window_size
    assert icr.sliding_window_stride == window_size
    assert len(doc_short.reorder_contexts) == 3
    assert len(doc_long.reorder_contexts) == 5


def test_rerank_handles_empty_documents_with_tok_results():
    icr = _make_stub_icr(window_size=4, stride=2)
    icr.get_sorted_docs = lambda *args, **kwargs: pytest.fail("should not score empty doc list")

    assert icr.rerank("query?", [], return_per_doc_results=False) == (([], []), None)
    assert icr.rerank("query?", [], return_per_doc_results="tok") == (([], []), [])


def test_rerank_overlapping_windows_return_all_docs_and_scores():
    icr = _make_stub_icr(window_size=4, stride=2)
    calls = []

    def fake_get_sorted(query, docs, return_per_doc_results=False, order="desc"):
        calls.append(docs)
        # Sort ascending by doc index suffix so higher doc index gets higher score.
        ranked = sorted(range(len(docs)), key=lambda i: int(docs[i].rsplit(" ", 1)[-1]))
        scores = [float(int(docs[i].rsplit(" ", 1)[-1])) for i in ranked]
        return (ranked, scores), None

    icr.get_sorted_docs = fake_get_sorted
    docs = [f"passage {i}" for i in range(5)]

    (sorted_ids, sorted_scores), per_doc = icr.rerank("query?", docs, order="desc")

    assert per_doc is None
    assert len(calls) == 2
    assert sorted_ids == [4, 3, 0, 2, 1]
    assert sorted_scores == [4.0, 3.0, 0.0, 2.0, 1.0]


@pytest.mark.parametrize(
    ("window_size", "stride"),
    [
        (0, 0),
        (4, 0),
        (4, -2),
        (4, None),
        (4, 5),
    ],
)
def test_rerank_rejects_invalid_window_or_stride(window_size, stride):
    icr = _make_stub_icr(window_size=window_size, stride=stride)
    calls = 0

    def bounded_get_sorted(query, docs, return_per_doc_results=False, order="desc"):
        nonlocal calls
        calls += 1
        if calls > 10:
            raise RuntimeError("infinite loop in rerank")
        n = len(docs)
        return (list(range(n)), [float(i) for i in range(n)]), None

    icr.get_sorted_docs = bounded_get_sorted
    with pytest.raises(ValueError, match="sliding_window"):
        icr.rerank("query?", [f"doc {i}" for i in range(5)])
