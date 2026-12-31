"""TransformerRanker should not default to CUDA when CUDA is unavailable."""

from unittest.mock import MagicMock, patch

import torch

from rankify.models.transformer_ranker import TransformerRanker


def _load(**kwargs):
    fake_model = MagicMock()

    def to(dev):
        if str(dev).startswith("cuda") and not torch.cuda.is_available():
            raise AssertionError(f"moved to {dev}")
        return fake_model

    fake_model.to.side_effect = to
    with (
        patch(
            "rankify.models.transformer_ranker.AutoModelForSequenceClassification.from_pretrained",
            return_value=fake_model,
        ),
        patch(
            "rankify.models.transformer_ranker.AutoTokenizer.from_pretrained",
            return_value=MagicMock(),
        ),
    ):
        ranker = TransformerRanker(method="transformer", model_name="dummy-model", **kwargs)
    return ranker, fake_model


def test_transformer_ranker_defaults_to_cpu_when_cuda_unavailable():
    with patch("rankify.utils.helper.torch.cuda.is_available", return_value=False):
        ranker, fake_model = _load()

    assert ranker.device == "cpu"
    fake_model.to.assert_called_once_with("cpu")
    fake_model.eval.assert_called_once()


def test_transformer_ranker_keeps_an_explicit_cpu_device():
    ranker, fake_model = _load(device="cpu")

    assert ranker.device == "cpu"
    fake_model.to.assert_called_once_with("cpu")


def test_transformer_ranker_treats_none_as_the_available_device():
    with patch("rankify.utils.helper.torch.cuda.is_available", return_value=False):
        ranker, fake_model = _load(device=None)

    assert ranker.device == "cpu"
    fake_model.to.assert_called_once_with("cpu")
