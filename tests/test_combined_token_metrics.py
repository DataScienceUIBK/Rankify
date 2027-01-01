from types import SimpleNamespace

import pytest

from rankify.metrics import base_metrics, metrics


@pytest.mark.parametrize("entry", ["legacy", "base", "classic"])
def test_combined_metrics_score_each_prediction_once(entry, monkeypatch):
    # Precision and recall can reach their maxima on different answers.
    answers = [["blue", "blue green red"], [], ["cat", "kitten"]]
    docs = [SimpleNamespace(answers=SimpleNamespace(answers=a)) for a in answers]
    predictions = ["blue green", "missing", "cat"]
    data = SimpleNamespace(documents=docs, predictions=predictions)
    module = metrics if entry == "legacy" else base_metrics
    if entry == "classic":
        pytest.importorskip("ragas")
        from rankify.metrics.generator_metrics import GeneratorMetrics

        compute = GeneratorMetrics(docs).classic
    else:
        compute = module.Metrics(docs).calculate_generation_metrics

    expected = {}
    for metric in (module.F1Score, module.PrecisionScore, module.RecallScore):
        expected.update(metric({}).calculate_metric(data)[0])

    calls = []
    original = module.F1Score.token_level_scores

    def counted(self, prediction, truths):
        calls.append(prediction)
        return original(self, prediction, truths)

    monkeypatch.setattr(module.F1Score, "token_level_scores", counted)
    result = compute(predictions)
    for key, score in expected.items():
        assert result[key] == score
    assert calls == predictions
