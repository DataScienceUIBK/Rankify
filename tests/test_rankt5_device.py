"""RankT5 should use the configured or available device instead of hardcoding CUDA."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from rankify.dataset.dataset import Answer, Context, Document, Question
from rankify.models.rankt5 import RankT5


class _RecordingBatch(dict):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.moved_to = []

    def to(self, device):
        self.moved_to.append(str(device))
        if str(device).startswith("cuda") and not torch.cuda.is_available():
            raise AssertionError("Torch not compiled with CUDA enabled")
        return self


def _make_document():
    return Document(
        question=Question("What is RankT5?"),
        answers=Answer(["A T5 reranker"]),
        contexts=[
            Context(text="Unrelated passage", id=0),
            Context(text="RankT5 fine-tunes T5 with ranking losses.", id=1),
        ],
    )


def test_rankt5_defaults_to_cpu_when_cuda_unavailable():
    fake_model = MagicMock()
    fake_model.to.side_effect = lambda dev: (
        (_ for _ in ()).throw(AssertionError("CUDA unavailable"))
        if str(dev).startswith("cuda")
        else fake_model
    )

    with (
        patch("rankify.models.rankt5.torch.cuda.is_available", return_value=False),
        patch(
            "rankify.models.rankt5.T5ForConditionalGeneration.from_pretrained",
            return_value=fake_model,
        ),
        patch("rankify.models.rankt5.T5Tokenizer.from_pretrained", return_value=MagicMock()),
    ):
        ranker = RankT5(method="rankt5", model_name="dummy-model")

    assert ranker.device == "cpu"
    fake_model.to.assert_called_once_with("cpu")
    fake_model.eval.assert_called_once()


@pytest.mark.parametrize("mode", ["rankt5", "monot5"])
def test_rankt5_rank_moves_inputs_to_configured_device(mode):
    recorded_batches = []

    def fake_tokenizer(texts, **kwargs):
        batch = _RecordingBatch({"input_ids": torch.zeros((len(texts), 4), dtype=torch.long)})
        recorded_batches.append(batch)
        return batch

    logits = torch.zeros((2, 32100), dtype=torch.float32)
    if mode == "rankt5":
        logits[0, 32089] = 0.2
        logits[1, 32089] = 1.5
    else:
        logits[0, 1176] = -1.0
        logits[0, 6136] = 1.0
        logits[1, 1176] = 2.0
        logits[1, 6136] = -1.0

    fake_model = MagicMock()
    fake_model.to.return_value = fake_model
    fake_model.generate.return_value = SimpleNamespace(scores=(logits,))

    with (
        patch("rankify.models.rankt5.torch.cuda.is_available", return_value=False),
        patch(
            "rankify.models.rankt5.T5ForConditionalGeneration.from_pretrained",
            return_value=fake_model,
        ),
        patch("rankify.models.rankt5.T5Tokenizer.from_pretrained", return_value=fake_tokenizer),
    ):
        ranker = RankT5(method=mode, model_name="dummy-model", device="cpu")
        doc = _make_document()
        ranker.rank([doc])

    assert ranker.device == "cpu"
    fake_model.to.assert_called_once_with("cpu")
    assert len(recorded_batches) == 1
    assert recorded_batches[0].moved_to == ["cpu"]
    assert [ctx.id for ctx in doc.reorder_contexts] == [1, 0]
    assert doc.reorder_contexts[0].score > doc.reorder_contexts[1].score


def test_rankt5_uses_cuda_by_default_when_available_and_honors_explicit_cpu():
    fake_model = MagicMock()
    fake_model.to.return_value = fake_model

    with (
        patch("rankify.models.rankt5.torch.cuda.is_available", return_value=True),
        patch(
            "rankify.models.rankt5.T5ForConditionalGeneration.from_pretrained",
            return_value=fake_model,
        ),
        patch("rankify.models.rankt5.T5Tokenizer.from_pretrained", return_value=MagicMock()),
    ):
        auto_ranker = RankT5(method="rankt5", model_name="dummy-model")
        cpu_ranker = RankT5(method="rankt5", model_name="dummy-model", device="cpu")

    assert auto_ranker.device == "cuda"
    assert cpu_ranker.device == "cpu"
    assert [call.args[0] for call in fake_model.to.call_args_list] == ["cuda", "cpu"]
