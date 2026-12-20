"""Regression tests for local qrels paths containing spaces."""

import subprocess
import sys
from unittest.mock import patch

import pytest

from rankify.metrics.base_metrics import Metrics as BaseMetrics
from rankify.metrics.metrics import Metrics
from rankify.metrics.retriever_metrics import RetrieverMetrics


@pytest.mark.parametrize(
    "metrics_class,method",
    [(Metrics, "calculate_trec_metrics"), (BaseMetrics, "calculate_trec_metrics"), (RetrieverMetrics, "trec_eval")],
)
def test_local_qrels_path_is_one_argument(tmp_path, metrics_class, method):
    qrels = tmp_path / "test qrels.txt"
    qrels.write_text("1 0 doc1 1\n")
    metrics = metrics_class([])

    with patch("subprocess.run", return_value=subprocess.CompletedProcess([], 0, "ndcg_cut_10 all 1.0\n")) as run:
        result = getattr(metrics, method)(qrel=qrels, map_cuts=[], mrr_cuts=[])

    assert result == {"ndcg@10": 1.0}
    argv = run.call_args.args[0]
    assert argv[:3] == [sys.executable, "-m", "pyserini.eval.trec_eval"]
    assert argv[-2] == str(qrels)
