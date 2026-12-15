"""Regression tests for a str raise in OpenaiClient and a missing math import."""

import pytest
import torch

from rankify.utils.api.openaiclient import OpenaiClient
from rankify.utils.retrievers.contriever.utils import CosineScheduler


def test_openai_client_without_key_raises_value_error():
    # `raise "Please provide OpenAI Key."` surfaced as an unrelated TypeError.
    with pytest.raises(ValueError, match="OpenAI Key"):
        OpenaiClient(keys=None)


def test_cosine_scheduler_decays_after_warmup():
    # lr_lambda used math.cos / math.pi without importing math (NameError on first step).
    param = torch.nn.Parameter(torch.zeros(1))
    optimizer = torch.optim.SGD([param], lr=1.0)
    scheduler = CosineScheduler(optimizer, warmup=2, total=10, ratio=0.1)
    assert scheduler.lr_lambda(2) == pytest.approx(1.0)
    assert scheduler.lr_lambda(10) == pytest.approx(0.1)
    scheduler.step()
