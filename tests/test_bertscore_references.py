"""BERTScore takes one reference group per prediction."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from rankify.dataset.dataset import Answer, Document, Question

from .stubbed_import import import_with_stubs


def test_bertscore_keeps_answer_aliases_grouped(monkeypatch):
    path = Path(__file__).resolve().parents[1] / "rankify" / "metrics" / "generator_metrics.py"
    metrics = import_with_stubs(
        "rankify.metrics.generator_metrics", path, {"rankify.metrics.ragas_bridge": Mock()}
    )
    docs = [
        Document(question=Question("Which city?"), answers=Answer(answers))
        for answers in [["NYC", "New York City"], ["Paris"], []]
    ]
    score = Mock(return_value=(np.array([1.0, 1.0, 0.0]),) * 3)
    monkeypatch.setitem(sys.modules, "bert_score", SimpleNamespace(score=score))

    predictions = ["NYC", "Paris", ""]
    result = metrics.GeneratorMetrics(docs).bertscore(predictions)

    score.assert_called_once_with(
        predictions, [["NYC", "New York City"], ["Paris"], [""]], lang="en", rescale_with_baseline=True
    )
    assert result["bertscore_f1"] == pytest.approx(2 / 3)
