import logging
import math
import warnings
from types import SimpleNamespace

import numpy as np
import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.flashrank import FlashRanker


class _FakeEncoding:
    def __init__(self):
        self.ids = [1, 2]
        self.type_ids = [0, 0]
        self.attention_mask = [1, 1]


class _FakeTokenizer:
    def encode_batch(self, pairs):
        return [_FakeEncoding() for _ in pairs]


class _FakeSession:
    def __init__(self, logits):
        self._logits = logits

    def run(self, _, onnx_input):
        return [self._logits]


def _make_pairwise_ranker(logits: np.ndarray) -> FlashRanker:
    ranker = FlashRanker.__new__(FlashRanker)
    ranker.logger = logging.getLogger("test_flashrank")
    ranker.llm_model = None
    ranker.tokenizer = _FakeTokenizer()
    ranker.session = _FakeSession(logits)
    return ranker


def _make_listwise_ranker(content, calls=None) -> FlashRanker:
    def create_chat_completion(messages):
        if calls is not None:
            calls.append(messages)
        return {"choices": [{"message": {"content": content}}]}

    ranker = FlashRanker.__new__(FlashRanker)
    ranker.logger = logging.getLogger("test_flashrank")
    ranker.llm_model = SimpleNamespace(create_chat_completion=create_chat_completion)
    return ranker


def _sample_contexts(scores=(0.1, 0.2, 0.3)):
    return [
        Context(id="c0", text="first passage", score=scores[0]),
        Context(id="c1", text="second passage", score=scores[1]),
        Context(id="c2", text="third passage", score=scores[2]),
    ]


def test_pairwise_softmax_handles_float32_positive_overflow():
    logits = np.array([[10.0, 95.0], [10.0, 5.0], [0.0, 100.0]], dtype=np.float32)
    ranker = _make_pairwise_ranker(logits)
    contexts = _sample_contexts()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        reordered = ranker._pairwisecrossencoding("query?", contexts)

    assert not caught
    assert [c.id for c in reordered] == ["c0", "c2", "c1"]
    assert all(isinstance(c.score, float) and math.isfinite(c.score) for c in reordered)
    assert reordered[0].score == pytest.approx(1.0)
    assert reordered[1].score == pytest.approx(1.0)
    assert reordered[2].score == pytest.approx(1.0 / (1.0 + math.exp(5.0)))


def test_pairwise_softmax_handles_float32_negative_underflow():
    logits = np.array([[-100.0, -90.0], [-90.0, -100.0]], dtype=np.float32)
    ranker = _make_pairwise_ranker(logits)
    contexts = _sample_contexts()[:2]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        reordered = ranker._pairwisecrossencoding("query?", contexts)

    assert not caught
    assert [c.id for c in reordered] == ["c0", "c1"]
    assert all(isinstance(c.score, float) and math.isfinite(c.score) for c in reordered)
    assert reordered[0].score == pytest.approx(1.0 / (1.0 + math.exp(-10.0)))
    assert reordered[1].score == pytest.approx(1.0 / (1.0 + math.exp(10.0)))


def test_pairwise_softmax_handles_float64_large_and_multiclass_logits():
    logits = np.array(
        [[1000.0, 1002.0], [1000.0, 999.0], [1000.0, 1005.0]],
        dtype=np.float64,
    )
    ranker = _make_pairwise_ranker(logits)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        reordered = ranker._pairwisecrossencoding("query?", _sample_contexts())

    assert not caught
    assert [c.id for c in reordered] == ["c2", "c0", "c1"]
    assert reordered[0].score == pytest.approx(1.0 / (1.0 + math.exp(-5.0)))
    assert reordered[1].score == pytest.approx(1.0 / (1.0 + math.exp(-2.0)))
    assert reordered[2].score == pytest.approx(1.0 / (1.0 + math.exp(1.0)))

    multiclass = np.array(
        [[1000.0, 1001.0, 1000.0], [1000.0, 1000.0, 1002.0]],
        dtype=np.float64,
    )
    mc_ranker = _make_pairwise_ranker(multiclass)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        mc_reordered = mc_ranker._pairwisecrossencoding("query?", _sample_contexts()[:2])

    assert not caught
    assert [c.id for c in mc_reordered] == ["c0", "c1"]
    assert mc_reordered[0].score == pytest.approx(math.e / (math.e + 2.0))
    assert mc_reordered[1].score == pytest.approx(1.0 / (math.exp(2.0) + 2.0))


@pytest.mark.parametrize(
    "logits",
    [
        np.array([[-100.0], [0.0], [100.0]], dtype=np.float32),
        np.array([[-1000.0], [0.0], [1000.0]], dtype=np.float64),
    ],
)
def test_pairwise_sigmoid_handles_extreme_logits_without_overflow(logits):
    ranker = _make_pairwise_ranker(logits)

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", RuntimeWarning)
        reordered = ranker._pairwisecrossencoding("query?", _sample_contexts())

    assert not caught
    assert [c.id for c in reordered] == ["c2", "c1", "c0"]
    assert all(isinstance(c.score, float) and math.isfinite(c.score) for c in reordered)
    assert [c.score for c in reordered] == pytest.approx([1.0, 0.5, 0.0])


def test_pairwise_normal_logits_match_reference_and_keep_originals_unchanged():
    logits = np.array([[0.2, 0.8], [1.5, -0.5], [-0.4, 2.1]], dtype=np.float32)
    ranker = _make_pairwise_ranker(logits)
    contexts = _sample_contexts(scores=(1.0, 2.0, 3.0))

    reordered = ranker._pairwisecrossencoding("query?", contexts)

    assert [c.id for c in reordered] == ["c2", "c0", "c1"]
    assert [c.score for c in contexts] == [1.0, 2.0, 3.0]
    for ctx, row in zip(reordered, [logits[2], logits[0], logits[1]]):
        expected = 1.0 / (1.0 + math.exp(-(float(row[1]) - float(row[0]))))
        assert isinstance(ctx.score, float)
        assert ctx.score == pytest.approx(expected)


@pytest.mark.parametrize(
    "content",
    [
        "[2] > [1] > [3]",
        " [2] > [1] > [3]\n",
        "[2] > [1] > [3].",
        "[2]>[1]>[3]",
        "Based on the 3 passages, the ranking is [2] > [1] > [3] because [2] matches.",
        "2 > 1 > 3",
    ],
)
def test_listwise_parses_formatted_and_noisy_outputs(content):
    ranker = _make_listwise_ranker(content)
    reordered = ranker._listwisellm("query?", _sample_contexts())
    assert [c.id for c in reordered] == ["c1", "c0", "c2"]


@pytest.mark.parametrize(
    ("content", "expected_ids"),
    [
        ("[2] > [2] > [1]", ["c1", "c0", "c2"]),
        ("[4] > [0] > [2] > [1]", ["c1", "c0", "c2"]),
        ("[2]", ["c1", "c0", "c2"]),
        ("I cannot rank these passages.", ["c0", "c1", "c2"]),
        ("", ["c0", "c1", "c2"]),
        (None, ["c0", "c1", "c2"]),
    ],
)
def test_listwise_deduplicates_filters_bounds_and_appends_missing(content, expected_ids):
    ranker = _make_listwise_ranker(content)
    reordered = ranker._listwisellm("query?", _sample_contexts())
    assert [c.id for c in reordered] == expected_ids


def test_listwise_returns_copies_and_skips_llm_for_empty_passages():
    calls = []
    ranker = _make_listwise_ranker("[2] > [1] > [3]", calls=calls)
    contexts = _sample_contexts()

    assert ranker._listwisellm("query?", []) == []
    assert calls == []

    reordered = ranker._listwisellm("query?", contexts)
    assert len(calls) == 1
    assert [c.id for c in reordered] == ["c1", "c0", "c2"]
    assert all(out_ctx is not orig_ctx for out_ctx, orig_ctx in zip(reordered, [contexts[1], contexts[0], contexts[2]]))


def test_rank_dispatches_pairwise_and_listwise_modes():
    doc_pairwise = Document(
        question=Question("What is Paris?"),
        answers=Answer(["capital"]),
        contexts=_sample_contexts(),
    )
    pairwise_ranker = _make_pairwise_ranker(
        np.array([[10.0, 95.0], [10.0, 5.0], [1000.0, 1002.0]], dtype=np.float32)
    )
    pairwise_ranker.rank([doc_pairwise])
    assert [c.id for c in doc_pairwise.reorder_contexts] == ["c0", "c2", "c1"]

    doc_listwise = Document(
        question=Question("What is Paris?"),
        answers=Answer(["capital"]),
        contexts=_sample_contexts(),
    )
    listwise_ranker = _make_listwise_ranker("Ranking: [3] > [1] > [2].")
    listwise_ranker.rank([doc_listwise])
    assert [c.id for c in doc_listwise.reorder_contexts] == ["c2", "c0", "c1"]
