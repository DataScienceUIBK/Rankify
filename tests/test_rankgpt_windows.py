"""Regression tests for RankGPT's overlapping passage windows."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rankify.models.rankgpt import RankGPT


def _document(size):
    contexts = [SimpleNamespace(text=f"passage {i}", id=i) for i in range(size)]
    return SimpleNamespace(
        question=SimpleNamespace(question="Which passage is relevant?"),
        contexts=contexts,
        reorder_contexts=None,
    )


def _ranker():
    # The model returns each window in reverse order, making the effects of
    # overlapping windows deterministic without loading weights or using an API.
    ranker = RankGPT.__new__(RankGPT)
    ranker.inference_times = []
    ranker._log_gpu_memory = lambda *args, **kwargs: None

    def reverse_window(messages, window_info=""):
        count = (len(messages) - 4) // 2
        return " > ".join(f"[{i}]" for i in range(count, 0, -1))

    ranker.run_llm_logged = MagicMock(side_effect=reverse_window)
    return ranker


@pytest.mark.parametrize("size,expected_calls", [(0, 0), (3, 1), (20, 1), (25, 2), (30, 2)])
def test_sliding_windows_cover_all_passages_without_loss(size, expected_calls):
    ranker = _ranker()
    document = _document(size)

    ranked = ranker.sliding_windows(document, rank_end=size)

    assert ranker.run_llm_logged.call_count == expected_calls
    assert sorted(p.id for p in ranked) == list(range(size))
    assert [p.id for p in document.contexts] == list(range(size))
    if size == 3:
        assert [p.id for p in ranked] == [2, 1, 0]


def test_promoted_passage_reaches_next_overlapping_window():
    ranker = _ranker()
    ranked = ranker.sliding_windows(_document(30), rank_end=30)

    second_messages = ranker.run_llm_logged.call_args_list[1].args[0]
    assert any("passage 29" in message["content"] for message in second_messages)
    assert ranked[0].id == 20


def test_rank_entrypoint_preserves_every_candidate():
    ranker = _ranker()
    ranker.window_size = 20
    ranker.step = 10
    document = _document(30)

    assert ranker.rank([document]) == [document]
    assert sorted(p.id for p in document.reorder_contexts) == list(range(30))


def test_default_end_is_bounded_by_available_passages():
    ranker = _ranker()
    ranked = ranker.sliding_windows(_document(3))

    assert [passage.id for passage in ranked] == [2, 1, 0]
    ranker.run_llm_logged.assert_called_once()


@pytest.mark.parametrize("window_size,step", [(0, 1), (20, 0), (10, 11)])
def test_invalid_window_configuration_is_rejected(window_size, step):
    with pytest.raises(ValueError, match="window_size and step"):
        _ranker().sliding_windows(_document(3), rank_end=3, window_size=window_size, step=step)


def test_atlascloud_qwen_preset_uses_atlas_gateway():
    from rankify.utils.pre_defind_models import HF_PRE_DEFIND_MODELS, URL

    assert HF_PRE_DEFIND_MODELS["rankgpt-api"]["atlascloud-qwen"] in URL
    ranker = RankGPT(method="rankgpt-api", model_name="atlascloud-qwen", api_key="test-key")

    assert ranker.url == "https://api.atlascloud.ai/v1"
    assert ranker.model_name == "qwen/qwen3.5-flash"
    assert str(ranker.model.client.base_url).rstrip("/") == "https://api.atlascloud.ai/v1"


def test_martllm_deepseek_preset_uses_martllm_api():
    from rankify.utils.pre_defind_models import HF_PRE_DEFIND_MODELS, URL

    assert HF_PRE_DEFIND_MODELS["rankgpt-api"]["martllm-deepseek"] in URL
    ranker = RankGPT(method="rankgpt-api", model_name="martllm-deepseek", api_key="test-key")

    assert ranker.url == "https://api.martllm.com/v1"
    assert ranker.model_name == "deepseek/deepseek-v4-flash"
    assert str(ranker.model.client.base_url).rstrip("/") == "https://api.martllm.com/v1"
