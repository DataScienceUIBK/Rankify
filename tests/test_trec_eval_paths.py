"""Regression tests for TREC evaluation paths and file lifetimes."""

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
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
    assert not Path(argv[-1]).exists()


@pytest.mark.parametrize(
    "metrics_class,method",
    [(Metrics, "calculate_trec_metrics"), (BaseMetrics, "calculate_trec_metrics"), (RetrieverMetrics, "trec_eval")],
)
def test_interrupted_evaluation_removes_run(tmp_path, metrics_class, method):
    qrels = tmp_path / "qrels.txt"
    qrels.write_text("1 0 文档 1\n", encoding="utf-8")
    context = SimpleNamespace(id="文档", score=1)
    metrics = metrics_class([SimpleNamespace(id=1, contexts=[context])])

    def interrupt(argv, **kwargs):
        assert Path(argv[-1]).read_text(encoding="utf-8").split()[:3] == ["1", "Q0", "文档"]
        raise KeyboardInterrupt

    with patch("tempfile.tempdir", str(tmp_path)), patch("subprocess.run", side_effect=interrupt) as run:
        with pytest.raises(KeyboardInterrupt):
            getattr(metrics, method)(qrel=qrels)

    assert not Path(run.call_args.args[0][-1]).exists()
    assert list(tmp_path.iterdir()) == [qrels]
    assert qrels.read_text(encoding="utf-8") == "1 0 文档 1\n"
