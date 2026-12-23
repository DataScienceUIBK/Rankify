"""Regression tests for ReActRAG search query dispatch and step edge cases."""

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
def react_modules():
    # rankify.generator.__init__ eagerly imports optional backends (e.g. litellm, vllm).
    # Load the ReAct modules directly so these tests run with core dependencies only.
    names = [
        "rankify.generator",
        "rankify.generator.models",
        "rankify.generator.models.base_rag_model",
        "rankify.generator.prompt_template",
        "rankify.generator.prompt_generator",
        "rankify.generator.rag_methods",
        "rankify.generator.rag_methods.base_rag_method",
        "rankify.generator.rag_methods.react_rag",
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
        _load("rankify.generator.rag_methods.base_rag_method", "rankify/generator/rag_methods/base_rag_method.py")
        react_mod = _load("rankify.generator.rag_methods.react_rag", "rankify/generator/rag_methods/react_rag.py")

        yield react_mod.ReActRAG, prompt_mod.PromptGenerator
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class FakeModel:
    def __init__(self, outputs, prompt_generator_cls):
        self.outputs = list(outputs)
        self.prompts = []
        self.prompt_generator = prompt_generator_cls(method="react-rag", model_type="fake")

    def generate(self, prompt, **kwargs):
        self.prompts.append(prompt)
        if not self.outputs:
            return "Final Answer: exhausted"
        return self.outputs.pop(0)


class FakeRetriever:
    def __init__(self, responses):
        self.responses = responses
        self.queries = []

    def retrieve(self, documents):
        doc = documents[0]
        self.queries.append(doc.question.question)
        doc.contexts = list(self.responses.get(doc.question.question, []))
        return [doc]


def _make_doc(question_text="Who won the World Cup after Germany in 2014?"):
    return Document(
        question=Question(question_text),
        answers=Answer(["France"]),
        contexts=[Context(id="0", text="Germany won in 2014.", title="2014")],
    )


def test_search_action_uses_parsed_query_not_original_question(react_modules):
    ReActRAG, PromptGenerator = react_modules
    model = FakeModel(
        [
            "Thought: Look up the 2018 World Cup.\nAction: Search[2018 FIFA World Cup winner]",
            "Thought: Verify the host.\nAction: Search[2018 World Cup final]",
            "Final Answer: France",
        ],
        PromptGenerator,
    )
    retriever = FakeRetriever({
        "2018 FIFA World Cup winner?": [
            Context(id="1", text="France won the 2018 FIFA World Cup."),
            Context(id="2", text="Croatia finished second."),
        ],
        "2018 World Cup final?": [
            Context(id="3", text="The final took place in Moscow."),
        ],
    })
    doc = _make_doc()
    original_question = doc.question.question
    original_contexts = list(doc.contexts)

    rag = ReActRAG(model=model, retriever=retriever, max_steps=5, max_contexts_per_search=1)
    answers = rag.answer_questions([doc])

    assert answers == ["France"]
    assert retriever.queries == ["2018 FIFA World Cup winner?", "2018 World Cup final?"]
    assert doc.question.question == original_question
    assert doc.contexts == original_contexts
    assert "France won the 2018 FIFA World Cup." in model.prompts[1]
    assert "Croatia finished second." not in model.prompts[1]
    assert "The final took place in Moscow." in model.prompts[2]


def test_blank_search_action_is_skipped_and_recorded_as_history(react_modules):
    ReActRAG, PromptGenerator = react_modules
    model = FakeModel(["Action: Search[   ]", "Final Answer: France"], PromptGenerator)
    retriever = FakeRetriever({})
    rag = ReActRAG(model=model, retriever=retriever, max_steps=3)

    answers = rag.answer_questions([_make_doc()])

    assert answers == ["France"]
    assert retriever.queries == []
    assert "Action: Search[   ]" in model.prompts[1]


def test_max_steps_zero_without_internal_knowledge_returns_empty_string(react_modules):
    ReActRAG, PromptGenerator = react_modules
    model = FakeModel([], PromptGenerator)
    retriever = FakeRetriever({})
    rag = ReActRAG(model=model, retriever=retriever, max_steps=0, use_internal_knowledge=False)

    assert rag.answer_questions([_make_doc()]) == [""]


def test_fallback_to_internal_knowledge_when_no_final_answer(react_modules):
    ReActRAG, PromptGenerator = react_modules
    model = FakeModel(["Thought: I need to think.", "Paris is nice.", "France"], PromptGenerator)
    retriever = FakeRetriever({})
    rag = ReActRAG(model=model, retriever=retriever, max_steps=2, use_internal_knowledge=True)

    answers = rag.answer_questions([_make_doc()])

    assert answers == ["France"]
    assert "using only your internal knowledge" in model.prompts[-1]


def test_returns_last_output_when_internal_knowledge_disabled(react_modules):
    ReActRAG, PromptGenerator = react_modules
    model = FakeModel(["Thought: step 1", "Thought: step 2"], PromptGenerator)
    retriever = FakeRetriever({})
    rag = ReActRAG(model=model, retriever=retriever, max_steps=2, use_internal_knowledge=False)

    assert rag.answer_questions([_make_doc()]) == ["Thought: step 2"]


@pytest.mark.parametrize("raw_query,expected", [
    ("  France 2018  ", "France 2018?"),
    ("Who won 2018?", "Who won 2018?"),
])
def test_search_query_whitespace_is_trimmed(react_modules, raw_query, expected):
    ReActRAG, PromptGenerator = react_modules
    model = FakeModel([f"Action: Search[{raw_query}]", "Final Answer: France"], PromptGenerator)
    retriever = FakeRetriever({expected: [Context(id="1", text="France won.")]})
    rag = ReActRAG(model=model, retriever=retriever, max_steps=3)

    assert rag.answer_questions([_make_doc()]) == ["France"]
    assert retriever.queries == [expected]
