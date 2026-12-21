"""save_documents should work when output_path has no directory part."""

import json

from rankify.dataset.dataset import Answer, Context, Dataset, Document, Question


def _documents():
    return [
        Document(
            question=Question("What is the capital of France?"),
            answers=Answer(["Paris"]),
            contexts=[
                Context(score=0.9, has_answer=True, id="1", title="Paris", text="Paris is the capital of France.")
            ],
        )
    ]


def test_save_json_to_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Dataset.save_documents(_documents(), "out.json")

    data = json.loads((tmp_path / "out.json").read_text(encoding="utf-8"))
    assert data[0]["question"] == "What is the capital of France?"
    assert data[0]["answers"] == ["Paris"]


def test_save_jsonl_to_bare_filename(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    Dataset.save_documents(_documents(), "out.jsonl")

    lines = (tmp_path / "out.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["answers"] == ["Paris"]


def test_save_creates_missing_directory(tmp_path):
    target = tmp_path / "nested" / "dir" / "out.json"
    Dataset.save_documents(_documents(), str(target))

    assert json.loads(target.read_text(encoding="utf-8"))[0]["answers"] == ["Paris"]
