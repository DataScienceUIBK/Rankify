"""Regression tests for decoding only newly generated tokens in HF RAG paths."""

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
def hf_modules():
    # rankify.generator.__init__ eagerly imports optional backends (e.g. litellm, vllm).
    # Load the target modules directly so these tests run with core dependencies only.
    names = [
        "rankify.generator",
        "rankify.generator.models",
        "rankify.generator.models.base_rag_model",
        "rankify.generator.models.huggingface_model",
        "rankify.generator.prompt_template",
        "rankify.generator.prompt_generator",
        "rankify.generator.rag_methods",
        "rankify.generator.rag_methods.base_rag_method",
        "rankify.generator.rag_methods.in_context_ralm_rag",
    ]
    saved = {name: sys.modules.get(name) for name in names}
    try:
        gen_pkg = types.ModuleType("rankify.generator")
        gen_pkg.__path__ = [str(ROOT / "rankify/generator")]
        sys.modules["rankify.generator"] = gen_pkg

        models_pkg = types.ModuleType("rankify.generator.models")
        models_pkg.__path__ = [str(ROOT / "rankify/generator/models")]
        sys.modules["rankify.generator.models"] = models_pkg

        rag_pkg = types.ModuleType("rankify.generator.rag_methods")
        rag_pkg.__path__ = [str(ROOT / "rankify/generator/rag_methods")]
        sys.modules["rankify.generator.rag_methods"] = rag_pkg

        _load("rankify.generator.models.base_rag_model", "rankify/generator/models/base_rag_model.py")
        _load("rankify.generator.prompt_template", "rankify/generator/prompt_template.py")
        prompt_mod = _load("rankify.generator.prompt_generator", "rankify/generator/prompt_generator.py")
        hf_mod = _load("rankify.generator.models.huggingface_model", "rankify/generator/models/huggingface_model.py")
        _load("rankify.generator.rag_methods.base_rag_method", "rankify/generator/rag_methods/base_rag_method.py")
        ralm_mod = _load(
            "rankify.generator.rag_methods.in_context_ralm_rag",
            "rankify/generator/rag_methods/in_context_ralm_rag.py",
        )
        yield hf_mod.HuggingFaceModel, ralm_mod.InContextRALMRAG, prompt_mod.PromptGenerator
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

    def to(self, device):
        return _Batch({k: v.to(device) for k, v in self.items()})


class _FakeTokenizer:
    def __init__(self, vocab_by_text=None, decode_map=None):
        self.eos_token = "</s>"
        self.eos_token_id = 2
        self.pad_token = "</s>"
        self.pad_token_id = 0
        self.vocab_by_text = vocab_by_text or {}
        self.decode_map = decode_map or {}

    def __call__(self, text, return_tensors="pt", padding=False, truncation=False):
        ids = self.vocab_by_text.get(text)
        if ids is None:
            ids = [100 + (i % 50) for i in range(max(1, len(text.split())))]
        tensor = torch.tensor([ids], dtype=torch.long)
        mask = torch.ones_like(tensor)
        return _Batch(input_ids=tensor, attention_mask=mask)

    def decode(self, token_ids, skip_special_tokens=True):
        seq = token_ids.tolist() if hasattr(token_ids, "tolist") else list(token_ids)
        return "".join(self.decode_map.get(tok, "") for tok in seq)


class _FakeCausalModel:
    def __init__(self, generated_sequences, is_encoder_decoder=False):
        self.device = torch.device("cpu")
        self.config = types.SimpleNamespace(is_encoder_decoder=is_encoder_decoder)
        self._generated_sequences = generated_sequences

    def generate(self, *args, **kwargs):
        if kwargs.get("num_return_sequences", 1) > 1:
            return torch.tensor(self._generated_sequences, dtype=torch.long)
        return torch.tensor([self._generated_sequences[0]], dtype=torch.long)


def test_hf_model_decodes_only_new_tokens_when_decoded_prompt_is_shorter(hf_modules):
    HuggingFaceModel, _, PromptGenerator = hf_modules
    # Prompt has extra whitespace that the tokenizer collapses on decode, so
    # text[len(prompt):] cuts off the start of "Paris".
    prompt = "Question:   capital of France?\nAnswer:"
    tokenizer = _FakeTokenizer(
        vocab_by_text={prompt: [10, 11, 12]},
        decode_map={10: "Question: ", 11: "capital of France?\n", 12: "Answer:", 20: " Paris", 21: "\nextra"},
    )
    model = _FakeCausalModel([[10, 11, 12, 20, 21]])
    wrapper = HuggingFaceModel("fake", tokenizer, model, PromptGenerator("basic-rag", "fake"))

    assert wrapper.generate(prompt) == "Paris"


def test_hf_model_decodes_only_new_tokens_when_decoded_prompt_is_longer(hf_modules):
    HuggingFaceModel, _, PromptGenerator = hf_modules
    prompt = "Q: capital?\nA:"
    tokenizer = _FakeTokenizer(
        vocab_by_text={prompt: [10, 11]},
        decode_map={10: "Q: capital?\n", 11: "A: Answer: ", 20: "Paris"},
    )
    model = _FakeCausalModel([[10, 11, 20]])
    wrapper = HuggingFaceModel("fake", tokenizer, model, PromptGenerator("basic-rag", "fake"))

    assert wrapper.generate(prompt) == "Paris"


def test_hf_model_multiple_return_sequences_and_stop_at_period(hf_modules):
    HuggingFaceModel, _, PromptGenerator = hf_modules
    prompt = "Question:   capital?\nAnswer:"
    tokenizer = _FakeTokenizer(
        vocab_by_text={prompt: [10, 11]},
        decode_map={10: "Question: ", 11: "capital?\nAnswer:", 20: " Paris. More", 21: " Lyon. More"},
    )
    model = _FakeCausalModel([[10, 11, 20], [10, 11, 21]])
    wrapper = HuggingFaceModel("fake", tokenizer, model, PromptGenerator("basic-rag", "fake"), stop_at_period=True)

    assert wrapper.generate(prompt, num_return_sequences=2) == ["Paris.", "Lyon."]


def test_hf_model_encoder_decoder_keeps_all_generated_tokens(hf_modules):
    HuggingFaceModel, _, PromptGenerator = hf_modules
    prompt = "Question: capital of France?\nAnswer:"
    tokenizer = _FakeTokenizer(
        vocab_by_text={prompt: [10, 11, 12, 13]},
        decode_map={20: "Paris"},
    )
    model = _FakeCausalModel([[20]], is_encoder_decoder=True)
    wrapper = HuggingFaceModel("fake-t5", tokenizer, model, PromptGenerator("basic-rag", "fake"))

    assert wrapper.generate(prompt) == "Paris"


def _make_ralm(ralm_cls, prompt_generator_cls, tokenizer, model, max_length, max_new_tokens=5):
    ralm = ralm_cls.__new__(ralm_cls)
    ralm.base_rag_model = types.SimpleNamespace(
        prompt_generator=prompt_generator_cls("in-context-ralm", "fake"),
    )
    ralm.model = model
    ralm.tokenizer = tokenizer
    ralm.device = "cpu"
    ralm.num_docs = 1
    ralm.max_length = max_length
    ralm.max_tokens_to_generate = max_new_tokens
    return ralm


def test_ralm_decodes_answer_after_prompt_truncation(hf_modules):
    _, InContextRALMRAG, PromptGenerator = hf_modules
    doc = Document(
        question=Question("What is the capital of France?"),
        answers=Answer(["Paris"]),
        contexts=[Context(id="0", title="France", text=" ".join(["context"] * 30))],
    )
    full_prompt = PromptGenerator("in-context-ralm", "fake").generate_user_prompt(
        doc.question.question,
        ["France\n\n" + doc.contexts[0].text],
    )
    # Truncation keeps the last 4 prompt tokens (10 - 6 = 4).
    full_ids = list(range(100, 112))
    kept_ids = full_ids[-4:]
    decode_map = {tid: "ctx " for tid in kept_ids}
    decode_map[200] = " Paris\nignored"
    tokenizer = _FakeTokenizer(vocab_by_text={full_prompt: full_ids}, decode_map=decode_map)
    model = _FakeCausalModel([kept_ids + [200]])

    ralm = _make_ralm(InContextRALMRAG, PromptGenerator, tokenizer, model, max_length=10, max_new_tokens=6)
    assert ralm.answer_questions([doc]) == ["Paris"]


def test_ralm_encoder_decoder_keeps_all_generated_tokens(hf_modules):
    _, InContextRALMRAG, PromptGenerator = hf_modules
    doc = Document(
        question=Question("What is the capital of France?"),
        answers=Answer(["Paris"]),
        contexts=[Context(id="0", title="France", text="The capital is Paris.")],
    )
    tokenizer = _FakeTokenizer(decode_map={200: "Paris"})
    model = _FakeCausalModel([[200]], is_encoder_decoder=True)

    ralm = _make_ralm(InContextRALMRAG, PromptGenerator, tokenizer, model, max_length=128, max_new_tokens=5)
    assert ralm.answer_questions([doc]) == ["Paris"]
