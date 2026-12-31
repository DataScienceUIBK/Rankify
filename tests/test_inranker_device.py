"""InRanker should default to CPU when CUDA is unavailable instead of hardcoding CUDA."""

from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

from tests.stubbed_import import import_with_stubs

INRANKER_PATH = Path(__file__).resolve().parents[1] / "rankify" / "models" / "inranker.py"


def _load_inranker(cuda_available: bool, fake_model):
    torch_mod = ModuleType("torch")
    torch_mod.bfloat16 = "bfloat16"
    torch_mod.float16 = "float16"
    torch_mod.float32 = "float32"
    torch_mod.cuda = SimpleNamespace(is_available=lambda: cuda_available)
    torch_mod.no_grad = lambda: (lambda fn: fn)
    torch_mod.Tensor = object

    fake_tokenizer = MagicMock()
    fake_tokenizer.get_vocab.return_value = {"\u2581false": 10, "\u2581true": 20}

    transformers_mod = ModuleType("transformers")
    transformers_mod.AutoTokenizer = SimpleNamespace(from_pretrained=lambda *a, **kw: fake_tokenizer)
    transformers_mod.AutoModelForSeq2SeqLM = SimpleNamespace(
        from_pretrained=lambda *a, **kw: fake_model
    )

    base_mod = ModuleType("rankify.models.base")
    base_mod.BaseRanking = type("BaseRanking", (), {})

    dataset_mod = ModuleType("rankify.dataset.dataset")
    dataset_mod.Document = object
    dataset_mod.Context = object

    tqdm_mod = ModuleType("tqdm")
    tqdm_mod.__path__ = []
    tqdm_mod.tqdm = lambda iterable, **kw: iterable
    tqdm_auto_mod = ModuleType("tqdm.auto")
    tqdm_auto_mod.tqdm = lambda iterable, **kw: iterable

    return import_with_stubs(
        "rankify.models.inranker",
        INRANKER_PATH,
        {
            "torch": torch_mod,
            "transformers": transformers_mod,
            "rankify.models.base": base_mod,
            "rankify.dataset.dataset": dataset_mod,
            "tqdm": tqdm_mod,
            "tqdm.auto": tqdm_auto_mod,
        },
    )


def test_inranker_defaults_to_cpu_when_cuda_unavailable():
    fake_model = MagicMock()
    fake_model.to.side_effect = lambda dev: (
        (_ for _ in ()).throw(AssertionError("CUDA unavailable"))
        if str(dev).startswith("cuda")
        else fake_model
    )

    mod = _load_inranker(cuda_available=False, fake_model=fake_model)
    ranker = mod.InRanker(method="inranker", model_name="dummy-model")

    assert ranker.device == "cpu"
    fake_model.to.assert_called_once_with("cpu")
    fake_model.eval.assert_called_once()


def test_inranker_handles_none_device_and_honors_explicit_device():
    fake_model = MagicMock()
    fake_model.to.return_value = fake_model

    mod = _load_inranker(cuda_available=True, fake_model=fake_model)
    auto_ranker = mod.InRanker(method="inranker", model_name="dummy-model")
    none_ranker = mod.InRanker(method="inranker", model_name="dummy-model", device=None)
    cpu_ranker = mod.InRanker(method="inranker", model_name="dummy-model", device="cpu")

    assert auto_ranker.device == "cuda"
    assert none_ranker.device == "cuda"
    assert cpu_ranker.device == "cpu"
    assert [call.args[0] for call in fake_model.to.call_args_list] == ["cuda", "cuda", "cpu"]
