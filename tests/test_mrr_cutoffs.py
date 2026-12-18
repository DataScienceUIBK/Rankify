"""Check the TREC arguments without requiring Java or a downloaded index."""

import subprocess
from types import SimpleNamespace

import pytest

from rankify.metrics.base_metrics import Metrics as BaseMetrics
from rankify.metrics.metrics import Metrics
from rankify.metrics.retriever_metrics import RetrieverMetrics


@pytest.mark.parametrize("evaluator", [Metrics, BaseMetrics, RetrieverMetrics])
def test_mrr_respects_each_cutoff(evaluator, monkeypatch):
    contexts = [SimpleNamespace(id=i, score=6 - i) for i in range(1, 6)]
    metric = evaluator([SimpleNamespace(id=1, contexts=contexts)])
    evaluate = metric.trec_eval if evaluator is RetrieverMetrics else metric.calculate_trec_metrics

    commands = []

    def fake_run(args, **kwargs):
        commands.append(args)
        return subprocess.CompletedProcess(args, 0, stdout="recip_rank all 0.2\n")

    monkeypatch.setattr(subprocess, "run", fake_run)
    evaluate(ndcg_cuts=[3], map_cuts=[3], mrr_cuts=[1, 3, 5, 10])

    mrr_commands = [args for args in commands if "recip_rank" in args]
    assert all("-M" not in args for args in commands if "recip_rank" not in args)
    assert [args[args.index("-M") + 1] for args in mrr_commands] == ["1", "3", "5", "10"]
