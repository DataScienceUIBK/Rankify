"""Regression tests for process_chunk_tabbed id handling."""

import importlib.util
import json
import sys
from pathlib import Path

module_path = Path(__file__).resolve().parents[1] / "rankify/retrievers/utils.py"
spec = importlib.util.spec_from_file_location("rankify_retriever_utils", module_path)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
process_chunk_tabbed = module.process_chunk_tabbed


def run(docs, start_idx=0):
    return process_chunk_tabbed([json.dumps(d) for d in docs], start_idx)


def test_integer_ids_do_not_crash():
    rows = run([{"id": 7, "contents": "hello", "title": "T"}])
    assert rows == ["7\thello\tT"]


def test_missing_id_uses_line_index():
    rows = run([{"contents": "a", "title": "A"}, {"contents": "b", "title": "B"}], start_idx=10)
    assert [r.split("\t")[0] for r in rows] == ["10", "11"]


def test_doc_prefix_is_still_stripped():
    rows = run([{"id": "doc42", "contents": "x", "title": "X"}])
    assert rows[0].split("\t")[0] == "42"


def test_zero_id_is_kept():
    rows = run([{"id": 0, "contents": "x", "title": "X"}], start_idx=5)
    assert rows[0].split("\t")[0] == "0"
