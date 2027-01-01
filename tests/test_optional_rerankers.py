"""A reranker should only need its own packages, not those of every other reranker."""

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]

# What `pip install rankify` leaves out. A module that is None cannot be imported.
CODE = """
import json, sys
sys.modules.update(dict.fromkeys(["llm_blender", "peft", "vllm"]))
from rankify.models.reranking import METHOD_MAP, Reranking

results = {method: METHOD_MAP[method].__name__ for method in ["flashrank", "monot5"]}
for method in ["blender_reranker", "llm2vec"]:
    try:
        Reranking(method=method)
    except ImportError as error:
        results[method] = str(error)
print(json.dumps(results))
"""


@pytest.fixture(scope="module")
def without_extras():
    """What the methods give in a new process, where no reranker is imported yet."""
    result = subprocess.run(
        [sys.executable, "-W", "ignore", "-c", CODE], cwd=ROOT, capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.splitlines()[-1])


def test_other_rerankers_work_without_the_extra_packages(without_extras):
    assert without_extras["flashrank"] == "FlashRanker"
    assert without_extras["monot5"] == "MonoT5"


@pytest.mark.parametrize(
    "method, package", [("blender_reranker", "llm_blender"), ("llm2vec", "peft")]
)
def test_a_missing_package_is_named(without_extras, method, package):
    assert without_extras[method] == (
        f"Reranking method '{method}' needs the package '{package}'. "
        'Install it with: pip install "rankify[reranking]"'
    )


@pytest.mark.parametrize(
    "missing, requirement",
    [
        ("peft", "rankify[reranking]"),  # comes with the extra
        ("ftfy", "ftfy"),  # does not
        ("fastchat", "fschat[model_worker]"),  # `pip install fastchat` is another project
        ("fastchat.model", "fschat[model_worker]"),  # and this is what it leaves missing
    ],
)
def test_the_hint_installs_the_missing_package(monkeypatch, missing, requirement):
    from rankify.utils import pre_defined_methods

    def import_module(name):
        raise ModuleNotFoundError(f"No module named '{missing}'", name=missing)

    monkeypatch.setattr(pre_defined_methods, "import_module", import_module)

    with pytest.raises(ImportError) as error:
        pre_defined_methods.RerankerMap({"some_method": "module.Class"})["some_method"]
    assert str(error.value).endswith(f'pip install "{requirement}"')


def test_every_method_names_an_existing_class():
    from rankify.utils.pre_defined_methods import METHOD_MAP, VLLM_METHODS

    for method, path in {**METHOD_MAP.data, **VLLM_METHODS}.items():
        module, name = path.split(".")
        source = (ROOT / "rankify" / "models" / f"{module}.py").read_text(encoding="utf-8")
        classes = [node.name for node in ast.parse(source).body if isinstance(node, ast.ClassDef)]
        assert name in classes, method


def test_a_reranker_can_be_added(monkeypatch):
    from rankify.utils.pre_defined_methods import METHOD_MAP

    class OwnReranker:
        pass

    monkeypatch.setitem(METHOD_MAP, "own", OwnReranker)

    assert "own" in METHOD_MAP
    assert METHOD_MAP["own"] is OwnReranker
