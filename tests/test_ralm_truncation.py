"""Offline regression tests for InContextRALMRAG prompt fitting."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest
import torch

from rankify.dataset.dataset import Answer, Context, Document, Question

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def ralm_modules():
    # rankify.generator.__init__ eagerly imports optional backends (litellm, vllm).
    names = [
        "rankify.generator",
        "rankify.generator.models",
        "rankify.generator.models.base_rag_model",
        "rankify.generator.prompt_template",
        "rankify.generator.prompt_generator",
        "rankify.generator.rag_methods",
        "rankify.generator.rag_methods.base_rag_method",
        "rankify.generator.rag_methods.in_context_ralm_rag",
    ]
    saved = {name: sys.modules.get(name) for name in names}
    try:
        for pkg_name, rel in [
            ("rankify.generator", "rankify/generator"),
            ("rankify.generator.models", "rankify/generator/models"),
            ("rankify.generator.rag_methods", "rankify/generator/rag_methods"),
        ]:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(ROOT / rel)]
            sys.modules[pkg_name] = pkg

        _load("rankify.generator.models.base_rag_model", "rankify/generator/models/base_rag_model.py")
        _load("rankify.generator.prompt_template", "rankify/generator/prompt_template.py")
        prompt_mod = _load("rankify.generator.prompt_generator", "rankify/generator/prompt_generator.py")
        _load("rankify.generator.rag_methods.base_rag_method", "rankify/generator/rag_methods/base_rag_method.py")
        ralm_mod = _load(
            "rankify.generator.rag_methods.in_context_ralm_rag",
            "rankify/generator/rag_methods/in_context_ralm_rag.py",
        )
        yield ralm_mod.InContextRALMRAG, prompt_mod.PromptGenerator
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class _Batch(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class _RightTruncatingTokenizer:
    """Mimics HF tokenizers: truncation=True drops tokens from the right."""

    def __init__(self, model_max_length):
        self.model_max_length = model_max_length
        self.pad_token_id = 0
        self.truncation_flags = []
        self._id_to_tok = {}
        self._tok_to_id = {}

    def _encode_tok(self, tok):
        if tok not in self._tok_to_id:
            tid = len(self._tok_to_id) + 1
            self._tok_to_id[tok] = tid
            self._id_to_tok[tid] = tok
        return self._tok_to_id[tok]

    def __call__(self, text, return_tensors="pt", padding=True, truncation=True):
        self.truncation_flags.append(truncation)
        tokens = text.split()
        if truncation and len(tokens) > self.model_max_length:
            tokens = tokens[: self.model_max_length]
        ids = [self._encode_tok(tok) for tok in tokens]
        mask = [1] * len(ids)
        return _Batch(
            input_ids=torch.tensor([ids], dtype=torch.long),
            attention_mask=torch.tensor([mask], dtype=torch.long),
        )

    def decode_ids(self, id_tensor):
        return [self._id_to_tok[int(tid)] for tid in id_tensor]

    def decode(self, id_tensor, skip_special_tokens=True):
        return " ".join(self._id_to_tok.get(int(tid), "") for tid in id_tensor)


class _EncodeDecodeTokenizer(_RightTruncatingTokenizer):
    """Also exposes encode()/decode() at single-character granularity."""

    def _split_tokens(self, text):
        tokens = []
        for word in text.split():
            if len(word) > 12:
                tokens.extend(word[i : i + 4] for i in range(0, len(word), 4))
            else:
                tokens.append(word)
        return tokens

    def __call__(self, text, return_tensors="pt", padding=True, truncation=True):
        self.truncation_flags.append(truncation)
        tokens = self._split_tokens(text)
        if truncation and len(tokens) > self.model_max_length:
            tokens = tokens[: self.model_max_length]
        ids = [self._encode_tok(tok) for tok in tokens]
        mask = [1] * len(ids)
        return _Batch(
            input_ids=torch.tensor([ids], dtype=torch.long),
            attention_mask=torch.tensor([mask], dtype=torch.long),
        )

    def encode(self, text, add_special_tokens=False):
        return [self._encode_tok(tok) for tok in self._split_tokens(text)]


class _RecordingModel:
    config = types.SimpleNamespace(is_encoder_decoder=False)

    def __init__(self, generated_token_id=999):
        self.generated_token_id = generated_token_id
        self.seen_input_ids = None
        self.seen_attention_mask = None

    def generate(self, input_ids, attention_mask=None, max_new_tokens=None, pad_token_id=None):
        self.seen_input_ids = input_ids.clone()
        self.seen_attention_mask = attention_mask.clone()
        new_tok = torch.tensor([[self.generated_token_id]], dtype=input_ids.dtype)
        return torch.cat([input_ids, new_tok], dim=-1)


def _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length, max_new_tokens, num_docs=1):
    ralm = ralm_cls.__new__(ralm_cls)
    ralm.base_rag_model = types.SimpleNamespace(prompt_generator=prompt_cls("in-context-ralm", "fake"))
    ralm.tokenizer = tokenizer
    ralm.model = model
    ralm.device = "cpu"
    ralm.num_docs = num_docs
    ralm.max_length = max_length
    ralm.max_tokens_to_generate = max_new_tokens
    return ralm


def test_default_prompt_drops_lowest_ranked_contexts_keeping_question_and_answer(ralm_modules):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _RightTruncatingTokenizer(model_max_length=55)
    tokenizer._tok_to_id["Paris"] = 999
    tokenizer._id_to_tok[999] = "Paris"
    model = _RecordingModel(generated_token_id=999)
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=55, max_new_tokens=5, num_docs=3)

    doc = Document(
        question=Question("Capital?"),
        answers=Answer(["Paris"]),
        contexts=[
            Context(id="0", title="TopDoc", text=" ".join(f"top{i}" for i in range(6))),
            Context(id="1", title="MidDoc", text=" ".join(f"mid{i}" for i in range(6))),
            Context(id="2", title="LowDoc", text=" ".join(f"low{i}" for i in range(20))),
        ],
    )

    answers = ralm.answer_questions([doc])

    assert answers == ["Paris"]
    assert all(flag is False for flag in tokenizer.truncation_flags)
    assert model.seen_input_ids.shape[-1] <= 50
    assert model.seen_attention_mask.shape[-1] == model.seen_input_ids.shape[-1]
    kept = " ".join(tokenizer.decode_ids(model.seen_input_ids[0]))
    assert "Question: Capital?" in kept
    assert "TopDoc" in kept and "top5" in kept
    assert "LowDoc" not in kept
    assert kept.endswith("Answer:")


def test_single_long_context_shortens_only_text_and_keeps_title_question_and_answer(ralm_modules):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _RightTruncatingTokenizer(model_max_length=55)
    tokenizer._tok_to_id["Paris"] = 999
    tokenizer._id_to_tok[999] = "Paris"
    model = _RecordingModel(generated_token_id=999)
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=55, max_new_tokens=5, num_docs=1)

    doc = Document(
        question=Question("Capital?"),
        answers=Answer(["Paris"]),
        contexts=[Context(id="0", title="France", text=" ".join(f"ctx{i}" for i in range(40)))],
    )

    answers = ralm.answer_questions([doc])

    assert answers == ["Paris"]
    assert model.seen_input_ids.shape[-1] == 50
    kept = " ".join(tokenizer.decode_ids(model.seen_input_ids[0]))
    assert "Question: Capital?" in kept
    assert "France" in kept
    assert "ctx0" in kept
    assert "ctx39" not in kept
    assert kept.endswith("Answer:")


def test_single_long_context_uses_encode_decode_when_available(ralm_modules):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _EncodeDecodeTokenizer(model_max_length=55)
    tokenizer._tok_to_id["Paris"] = 999
    tokenizer._id_to_tok[999] = "Paris"
    model = _RecordingModel(generated_token_id=999)
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=55, max_new_tokens=5, num_docs=1)

    doc = Document(
        question=Question("Capital?"),
        answers=Answer(["Paris"]),
        contexts=[Context(id="0", title="France", text="a" * 200)],
    )

    answers = ralm.answer_questions([doc])

    assert answers == ["Paris"]
    assert model.seen_input_ids.shape[-1] == 50
    kept = tokenizer.decode_ids(model.seen_input_ids[0])
    assert "France" in kept
    assert "aaaa" in kept
    assert kept[-1] == "Answer:"


def test_suffix_question_custom_prompt_preserves_question_and_answer(ralm_modules):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _RightTruncatingTokenizer(model_max_length=25)
    tokenizer._tok_to_id["Paris"] = 999
    tokenizer._id_to_tok[999] = "Paris"
    model = _RecordingModel(generated_token_id=999)
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=25, max_new_tokens=5, num_docs=2)

    doc = Document(
        question=Question("Capital?"),
        answers=Answer(["Paris"]),
        contexts=[
            Context(id="0", title="T0", text=" ".join(f"ctx{i}" for i in range(40))),
            Context(id="1", title="T1", text="low0 low1 low2"),
        ],
    )
    answers = ralm.answer_questions(
        [doc],
        custom_prompt="Contexts:\n{contexts}\nQuestion: {question}\nAnswer:",
    )

    assert answers == ["Paris"]
    kept_tokens = tokenizer.decode_ids(model.seen_input_ids[0])
    assert len(kept_tokens) <= 20
    assert "T0" in kept_tokens and "ctx0" in kept_tokens
    assert "T1" not in kept_tokens
    assert kept_tokens[-3:] == ["Question:", "Capital?", "Answer:"]


def test_drops_context_when_title_alone_exceeds_budget(ralm_modules):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _RightTruncatingTokenizer(model_max_length=55)
    tokenizer._tok_to_id["Paris"] = 999
    tokenizer._id_to_tok[999] = "Paris"
    model = _RecordingModel(generated_token_id=999)
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=55, max_new_tokens=5, num_docs=1)

    doc = Document(
        question=Question("Capital?"),
        answers=Answer(["Paris"]),
        contexts=[Context(id="0", title=" ".join(f"title{i}" for i in range(40)), text="body")],
    )

    answers = ralm.answer_questions([doc])

    assert answers == ["Paris"]
    kept = " ".join(tokenizer.decode_ids(model.seen_input_ids[0]))
    assert "Question: Capital?" in kept
    assert "title0" not in kept
    assert kept.endswith("Answer:")


def test_short_prompt_within_budget_is_not_truncated(ralm_modules):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _RightTruncatingTokenizer(model_max_length=64)
    tokenizer._tok_to_id["Paris"] = 999
    tokenizer._id_to_tok[999] = "Paris"
    model = _RecordingModel(generated_token_id=999)
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=64, max_new_tokens=8)

    doc = Document(
        question=Question("Capital?"),
        answers=Answer(["Paris"]),
        contexts=[Context(id="0", title="France", text="Paris is the capital.")],
    )

    answers = ralm.answer_questions([doc], custom_prompt="Context: {contexts}\nQuestion: {question}\nAnswer:")
    assert answers == ["Paris"]
    kept_tokens = tokenizer.decode_ids(model.seen_input_ids[0])
    assert kept_tokens[0] == "Context:"
    assert kept_tokens[-1] == "Answer:"


@pytest.mark.parametrize("max_new_tokens", [10, 12])
def test_rejects_max_tokens_to_generate_at_or_above_max_length(ralm_modules, max_new_tokens):
    ralm_cls, prompt_cls = ralm_modules
    tokenizer = _RightTruncatingTokenizer(model_max_length=10)
    model = _RecordingModel()
    ralm = _make_ralm(ralm_cls, prompt_cls, tokenizer, model, max_length=10, max_new_tokens=max_new_tokens)

    with pytest.raises(ValueError, match="max_tokens_to_generate"):
        ralm.answer_questions([])
