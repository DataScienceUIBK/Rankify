"""Offline regression tests for SelfConsistencyRAG answer selection."""

import copy
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from rankify.dataset.dataset import Answer, Context, Document, Question

ROOT = Path(__file__).resolve().parents[1]


def _load(name, relpath):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def sc_module():
    # rankify.generator.__init__ eagerly imports optional backends (litellm, vllm).
    names = [
        "rankify.generator",
        "rankify.generator.models",
        "rankify.generator.models.base_rag_model",
        "rankify.generator.prompt_template",
        "rankify.generator.prompt_generator",
        "rankify.generator.rag_methods",
        "rankify.generator.rag_methods.base_rag_method",
        "rankify.generator.rag_methods.self_consistency_rag",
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
        _load("rankify.generator.prompt_generator", "rankify/generator/prompt_generator.py")
        _load("rankify.generator.rag_methods.base_rag_method", "rankify/generator/rag_methods/base_rag_method.py")
        yield _load(
            "rankify.generator.rag_methods.self_consistency_rag",
            "rankify/generator/rag_methods/self_consistency_rag.py",
        )
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class _FakeModel:
    def __init__(self, samples):
        self.samples = samples
        self.prompt_generator = types.SimpleNamespace(
            generate_user_prompt=lambda question, contexts, custom_prompt=None: question
        )

    def generate(self, prompt, num_return_sequences=1, **kwargs):
        return self.samples


class _ContextScoringReranker:
    """Mimics BaseRanking: reorders doc.contexts into doc.reorder_contexts only."""

    def __init__(self, score_by_text):
        self.score_by_text = score_by_text
        self.calls = []

    def rank(self, documents):
        self.calls.append(documents)
        for doc in documents:
            ranked = copy.deepcopy(doc.contexts)
            for ctx in ranked:
                ctx.score = self.score_by_text.get(ctx.text, 0.0)
            ranked.sort(key=lambda ctx: ctx.score, reverse=True)
            doc.reorder_contexts = ranked
        return documents


def _sample_document():
    return Document(
        question=Question("What is the largest Portuguese-speaking city in the world?"),
        answers=Answer(["Sao Paulo"]),
        contexts=[Context(id="doc-1", title="Facts", text="Sao Paulo is the largest.", score=0.9)],
    )


def test_reranker_breaks_ties_using_contexts_instead_of_returning_first(sc_module):
    doc = _sample_document()
    model = _FakeModel(["Lisbon", "Rio de Janeiro", "Sao Paulo"])
    reranker = _ContextScoringReranker(
        {"Lisbon": 0.1, "Rio de Janeiro": 0.4, "Sao Paulo": 0.95}
    )
    rag = sc_module.SelfConsistencyRAG(model=model, num_samples=3, reranker=reranker)

    answers = rag.answer_questions([doc])

    assert answers == ["Sao Paulo"]
    assert len(reranker.calls) == 1
    assert len(reranker.calls[0]) == 1
    ranked_doc = reranker.calls[0][0]
    assert [ctx.text for ctx in ranked_doc.contexts] == ["Lisbon", "Rio de Janeiro", "Sao Paulo"]
    assert ranked_doc.answers.answers == []
    assert [ctx.text for ctx in doc.contexts] == ["Sao Paulo is the largest."]
    assert doc.reorder_contexts is None


def test_clear_majority_wins_without_calling_reranker(sc_module):
    doc = _sample_document()
    model = _FakeModel(["Sao Paulo", "Sao Paulo", "verbose wrong repeat of the question"])
    reranker = _ContextScoringReranker(
        {"Sao Paulo": 0.1, "verbose wrong repeat of the question": 0.99}
    )
    rag = sc_module.SelfConsistencyRAG(model=model, num_samples=3, reranker=reranker)

    assert rag.answer_questions([doc]) == ["Sao Paulo"]
    assert reranker.calls == []


def test_reranker_only_scores_tied_top_candidates_after_stripping_blanks(sc_module):
    doc = _sample_document()
    model = _FakeModel(["  ", "Lisbon", "  Sao Paulo\n", "Lisbon", "Sao Paulo", "Rio", ""])
    reranker = _ContextScoringReranker({"Lisbon": 0.2, "Sao Paulo": 0.9, "Rio": 0.99})
    rag = sc_module.SelfConsistencyRAG(model=model, num_samples=7, reranker=reranker)

    answers = rag.answer_questions([doc])

    assert answers == ["Sao Paulo"]
    assert len(reranker.calls) == 1
    candidate_texts = [ctx.text for ctx in reranker.calls[0][0].contexts]
    assert candidate_texts == ["Lisbon", "Sao Paulo"]


def test_reranker_short_circuits_unanimous_or_empty_samples(sc_module):
    doc = _sample_document()
    reranker = _ContextScoringReranker({})

    unanimous = sc_module.SelfConsistencyRAG(
        model=_FakeModel(["  Sao Paulo ", "Sao Paulo"]),
        num_samples=2,
        reranker=reranker,
    )
    assert unanimous.answer_questions([doc]) == ["Sao Paulo"]
    assert reranker.calls == []

    all_blank = sc_module.SelfConsistencyRAG(
        model=_FakeModel(["", "   "]),
        num_samples=2,
        reranker=reranker,
    )
    assert all_blank.answer_questions([doc]) == [""]
    assert reranker.calls == []

    empty = sc_module.SelfConsistencyRAG(
        model=_FakeModel([]),
        num_samples=2,
        reranker=reranker,
    )
    assert empty.answer_questions([doc]) == [""]
    assert reranker.calls == []


def test_reranker_falls_back_to_contexts_if_reorder_contexts_unset(sc_module):
    class _NoReorderReranker:
        def rank(self, documents):
            return documents

    doc = _sample_document()
    rag = sc_module.SelfConsistencyRAG(
        model=_FakeModel(["Sao Paulo", "Lisbon"]),
        num_samples=2,
        reranker=_NoReorderReranker(),
    )
    assert rag.answer_questions([doc]) == ["Sao Paulo"]


def test_majority_vote_still_works_and_handles_string_blanks_or_empty(sc_module):
    doc = _sample_document()

    majority = sc_module.SelfConsistencyRAG(
        model=_FakeModel(["Lisbon", " Sao Paulo ", "Sao Paulo"]),
        num_samples=3,
    )
    assert majority.answer_questions([doc]) == ["Sao Paulo"]

    skips_blanks = sc_module.SelfConsistencyRAG(
        model=_FakeModel(["", "  ", "Sao Paulo"]),
        num_samples=3,
    )
    assert skips_blanks.answer_questions([doc]) == ["Sao Paulo"]

    single_str = sc_module.SelfConsistencyRAG(model=_FakeModel("  Sao Paulo "), num_samples=1)
    assert single_str.answer_questions([doc]) == ["Sao Paulo"]

    empty = sc_module.SelfConsistencyRAG(model=_FakeModel([]), num_samples=2)
    assert empty.answer_questions([doc]) == [""]
