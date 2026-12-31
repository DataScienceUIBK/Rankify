"""Tests for UPR device default, parameter freezing, and random seeding."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import numpy as np

from .stubbed_import import import_with_stubs

UPR_PATH = Path(__file__).resolve().parents[1] / "rankify" / "models" / "upr.py"


def _load_upr_module(cuda_available: bool = False):
    torch_stub = ModuleType("torch")
    torch_stub.float16 = "float16"
    torch_stub.float32 = "float32"
    torch_stub.bfloat16 = "bfloat16"
    torch_stub.cuda = SimpleNamespace(is_available=lambda: cuda_available)
    torch_stub.manual_seed = MagicMock()

    torch_dist_stub = ModuleType("torch.distributed")

    transformers_stub = ModuleType("transformers")
    transformers_stub.T5Tokenizer = MagicMock()
    transformers_stub.T5ForConditionalGeneration = MagicMock()
    transformers_stub.AutoTokenizer = MagicMock()
    transformers_stub.AutoModelForCausalLM = MagicMock()
    transformers_stub.logging = SimpleNamespace(set_verbosity_error=lambda: None)

    tqdm_stub = ModuleType("tqdm")
    tqdm_stub.tqdm = lambda it, **kw: it

    dataset_stub = ModuleType("rankify.dataset.dataset")
    dataset_stub.Document = object

    base_stub = ModuleType("rankify.models.base")

    class _BaseRanking:
        pass

    base_stub.BaseRanking = _BaseRanking

    stubs = {
        "torch": torch_stub,
        "torch.distributed": torch_dist_stub,
        "transformers": transformers_stub,
        "tqdm": tqdm_stub,
        "rankify.dataset.dataset": dataset_stub,
        "rankify.models.base": base_stub,
    }
    return import_with_stubs("rankify.models.upr", UPR_PATH, stubs), torch_stub, transformers_stub


class _FakeParam:
    def __init__(self):
        self.requires_grad = True


def _make_fake_model():
    params = [_FakeParam(), _FakeParam()]
    model = MagicMock()
    model.parameters.return_value = params
    model.cuda.side_effect = AssertionError("CUDA is not available")
    return model, params


def test_upr_defaults_use_gpu_to_cuda_availability_and_freezes_params():
    upr_mod, _, transformers_stub = _load_upr_module(cuda_available=False)
    fake_model, params = _make_fake_model()
    transformers_stub.T5ForConditionalGeneration.from_pretrained.return_value = fake_model
    transformers_stub.T5Tokenizer.from_pretrained.return_value = MagicMock()

    ranker = upr_mod.UPR(method="upr", model_name="google/t5-small-lm-adapt")

    assert ranker.use_gpu is False
    fake_model.cuda.assert_not_called()
    fake_model.eval.assert_called_once()
    assert all(p.requires_grad is False for p in params)
    assert all(not hasattr(p, "required_grad") for p in params)


def test_upr_uses_gpu_when_cuda_available_and_honors_explicit_false():
    upr_mod, _, transformers_stub = _load_upr_module(cuda_available=True)

    gpu_model = MagicMock()
    gpu_model.parameters.return_value = [_FakeParam()]
    gpu_model.cuda.return_value = gpu_model
    transformers_stub.T5ForConditionalGeneration.from_pretrained.return_value = gpu_model
    transformers_stub.T5Tokenizer.from_pretrained.return_value = MagicMock()

    auto_ranker = upr_mod.UPR(method="upr", model_name="google/t5-small-lm-adapt")
    assert auto_ranker.use_gpu is True
    gpu_model.cuda.assert_called_once()

    cpu_model, _ = _make_fake_model()
    transformers_stub.T5ForConditionalGeneration.from_pretrained.return_value = cpu_model
    cpu_ranker = upr_mod.UPR(method="upr", model_name="google/t5-small-lm-adapt", use_gpu=False)
    assert cpu_ranker.use_gpu is False
    cpu_model.cuda.assert_not_called()


def test_set_random_seed_seeds_numpy_random():
    upr_mod, torch_stub, _ = _load_upr_module(cuda_available=False)

    upr_mod.set_random_seed(42)
    first = np.random.rand()
    upr_mod.set_random_seed(42)
    second = np.random.rand()

    assert first == second
    assert torch_stub.manual_seed.call_count == 2
