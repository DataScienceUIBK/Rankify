"""Offline regression tests for RankListwiseOSLLM token estimates and prompt truncation."""

import importlib
import importlib.machinery
import importlib.util
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _make_stub_module(name, attrs=None):
    mod = types.ModuleType(name)
    mod.__spec__ = importlib.machinery.ModuleSpec(name, None)
    for k, v in (attrs or {}).items():
        setattr(mod, k, v)
    return mod


@pytest.fixture
def ranklistwise_modules():
    stub_names = [
        "vllm",
        "ftfy",
        "dotenv",
        "fastchat",
        "fastchat.model",
        "sglang",
        "rankify.utils.models.rank_listwise_os_llm",
        "rankify.utils.models.rank_llm.rerank.listwise.rank_listwise_os_llm",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        if "vllm" not in sys.modules:
            sys.modules["vllm"] = _make_stub_module(
                "vllm", {"LLM": object, "SamplingParams": object, "RequestOutput": object}
            )
        if "ftfy" not in sys.modules:
            sys.modules["ftfy"] = _make_stub_module("ftfy", {"fix_text": lambda s: s})
        if "dotenv" not in sys.modules:
            sys.modules["dotenv"] = _make_stub_module("dotenv", {"load_dotenv": lambda *a, **kw: False})
        if "fastchat" not in sys.modules:
            fastchat_mod = _make_stub_module("fastchat")
            fastchat_mod.__path__ = []
            sys.modules["fastchat"] = fastchat_mod
        if "fastchat.model" not in sys.modules:
            sys.modules["fastchat.model"] = _make_stub_module(
                "fastchat.model",
                {"get_conversation_template": lambda *a, **kw: None, "load_model": lambda *a, **kw: None},
            )

        standalone = importlib.import_module("rankify.utils.models.rank_listwise_os_llm")
        vendored = importlib.import_module(
            "rankify.utils.models.rank_llm.rerank.listwise.rank_listwise_os_llm"
        )
        yield standalone, vendored
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class _RecordingTokenizer:
    """Encodes whitespace tokens with a distinct count for alpha vs numeric IDs."""

    def __init__(self):
        self.encoded_texts = []

    def encode(self, text):
        self.encoded_texts.append(text)
        return text.split()

    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "\n".join(m["content"] for m in messages)


def _make_standalone(mod, tokenizer, context_size=120, window_size=4):
    obj = mod.RankListwiseOSLLM.__new__(mod.RankListwiseOSLLM)
    obj._model = "fake"
    obj._context_size = context_size
    obj._window_size = window_size
    obj._num_few_shot_examples = 0
    obj._system_message = None
    obj.system_message_supported = False
    obj._variable_passages = True
    obj._tokenizer = tokenizer
    obj._output_token_estimate = None
    return obj


def _make_vendored(mod, tokenizer, context_size=120, window_size=4):
    obj = mod.RankListwiseOSLLM.__new__(mod.RankListwiseOSLLM)
    obj._model = "fake"
    obj._context_size = context_size
    obj._window_size = window_size
    obj._num_few_shot_examples = 0
    obj._system_message = None
    obj._variable_passages = True
    obj._tokenizer = tokenizer
    obj._output_token_estimate = None
    obj._vllm_batched = True
    obj._sglang_batched = False
    return obj


def test_standalone_num_output_tokens_matches_use_alpha_and_caches_separately(ranklistwise_modules):
    standalone, _ = ranklistwise_modules
    tok = _RecordingTokenizer()
    llm = _make_standalone(standalone, tok, window_size=4)

    numeric_count = llm.num_output_tokens(use_alpha=False, current_window_size=4)
    alpha_count = llm.num_output_tokens(use_alpha=True, current_window_size=4)

    assert tok.encoded_texts[0] == "[1] > [2] > [3] > [4]"
    assert tok.encoded_texts[1] == "[A] > [B] > [C] > [D]"
    assert numeric_count == len(tok.encoded_texts[0].split()) - 1
    assert alpha_count == len(tok.encoded_texts[1].split()) - 1
    assert len(tok.encoded_texts) == 2

    # Repeated calls reuse the per-(use_alpha, window_size) cache entry.
    assert llm.num_output_tokens(use_alpha=False, current_window_size=4) == numeric_count
    assert llm.num_output_tokens(use_alpha=True, current_window_size=4) == alpha_count
    assert len(tok.encoded_texts) == 2


def test_vendored_num_output_tokens_matches_use_alpha_and_caches_separately(ranklistwise_modules):
    _, vendored = ranklistwise_modules
    tok = _RecordingTokenizer()
    llm = _make_vendored(vendored, tok, window_size=4)

    numeric_count = llm.num_output_tokens(current_window_size=4, use_alpha=False)
    alpha_count = llm.num_output_tokens(current_window_size=4, use_alpha=True)

    assert tok.encoded_texts[0] == "[1] > [2] > [3] > [4]"
    assert tok.encoded_texts[1] == "[A] > [B] > [C] > [D]"
    assert numeric_count == len(tok.encoded_texts[0].split()) - 1
    assert alpha_count == len(tok.encoded_texts[1].split()) - 1
    assert len(tok.encoded_texts) == 2

    assert llm.num_output_tokens(current_window_size=4, use_alpha=False) == numeric_count
    assert llm.num_output_tokens(current_window_size=4, use_alpha=True) == alpha_count
    assert len(tok.encoded_texts) == 2


def test_standalone_create_prompt_passes_use_alpha_and_window_size(ranklistwise_modules):
    standalone, _ = ranklistwise_modules
    tok = _RecordingTokenizer()
    llm = _make_standalone(standalone, tok, context_size=200, window_size=20)
    result = standalone.Result(
        query="capital of France",
        hits=[
            {"docid": "0", "content": "Paris is the capital.", "rank": 1, "score": 1.0},
            {"docid": "1", "content": "Berlin is in Germany.", "rank": 2, "score": 0.5},
        ],
    )

    llm.create_prompt(result, use_alpha=False, rank_start=0, rank_end=2)

    assert "[1] > [2]" in tok.encoded_texts
    assert "[A] > [B]" not in tok.encoded_texts


def test_standalone_create_prompt_stops_when_max_length_reaches_zero(ranklistwise_modules):
    standalone, _ = ranklistwise_modules
    tok = _RecordingTokenizer()
    # Smaller than the fixed instruction overhead so even empty passages exceed budget.
    llm = _make_standalone(standalone, tok, context_size=10, window_size=2)
    result = standalone.Result(
        query="q",
        hits=[
            {"docid": "0", "content": " ".join(f"w{i}" for i in range(40)), "rank": 1, "score": 1.0},
            {"docid": "1", "content": " ".join(f"v{i}" for i in range(40)), "rank": 2, "score": 0.5},
        ],
    )

    orig_encode = tok.encode
    calls = 0

    def bounded_encode(text):
        nonlocal calls
        calls += 1
        if calls > 500:
            raise RuntimeError("create_prompt exceeded 500 encode calls (infinite loop)")
        return orig_encode(text)

    tok.encode = bounded_encode
    prompt, _ = llm.create_prompt(result, use_alpha=False, rank_start=0, rank_end=2)

    assert "w39" not in prompt
    assert "v39" not in prompt
    assert "[1] \n" in prompt
    assert "[2] \n" in prompt


def test_vendored_create_prompt_stops_when_max_length_reaches_zero(ranklistwise_modules):
    _, vendored = ranklistwise_modules
    tok = _RecordingTokenizer()
    llm = _make_vendored(vendored, tok, context_size=10, window_size=2)
    llm._model = "rank_zephyr"
    result = types.SimpleNamespace(
        query={"text": "q"},
        candidates=[
            {"docid": "0", "doc": {"text": " ".join(f"w{i}" for i in range(40))}, "score": 1.0},
            {"docid": "1", "doc": {"text": " ".join(f"v{i}" for i in range(40))}, "score": 0.5},
        ],
    )

    orig_encode = tok.encode
    calls = 0

    def bounded_encode(text):
        nonlocal calls
        calls += 1
        if calls > 500:
            raise RuntimeError("create_prompt exceeded 500 encode calls (infinite loop)")
        return orig_encode(text)

    tok.encode = bounded_encode
    prompt, _ = llm.create_prompt(result, rank_start=0, rank_end=2, use_alpha=False)

    assert "w39" not in prompt
    assert "v39" not in prompt
    assert "[1] \n" in prompt
    assert "[2] \n" in prompt
