"""Regression tests for Dataset.load_dataset_qa file handling."""

import json

from rankify.dataset.dataset import Dataset


def test_jsonl_with_blank_lines_loads(tmp_path):
    path = tmp_path / "qa.jsonl"
    rows = [{"question": "q1", "answers": ["a1"]}, {"question": "q2", "answer": "a2"}]
    path.write_text(
        json.dumps(rows[0]) + "\n\n" + json.dumps(rows[1]) + "\n\n", encoding="utf-8"
    )

    docs = Dataset.load_dataset_qa(str(path))

    assert [d.question.question for d in docs] == ["q1?", "q2?"]
    assert docs[1].answers.answers == ["a2"]


def test_jsonl_without_blank_lines_unchanged(tmp_path):
    path = tmp_path / "qa.jsonl"
    path.write_text(json.dumps({"question": "q", "answers": ["a"]}) + "\n", encoding="utf-8")

    docs = Dataset.load_dataset_qa(str(path))

    assert len(docs) == 1
