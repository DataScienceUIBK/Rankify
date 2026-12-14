import torch

from rankify.utils.helper import get_dtype


def test_get_dtype_string_selection():
    assert get_dtype("fp16", "cuda") == torch.float16
    assert get_dtype("float16", "cuda") == torch.float16
    assert get_dtype("bf16", "cuda") == torch.bfloat16
    assert get_dtype("bfloat16", "cuda") == torch.bfloat16
    assert get_dtype("fp32", "cuda") == torch.float32
    assert get_dtype("float32", "cuda") == torch.float32
    assert get_dtype(None, "cuda") == torch.float32
    assert get_dtype("bf16", "cpu") == torch.float32
    assert get_dtype(torch.bfloat16, "cuda") == torch.bfloat16
