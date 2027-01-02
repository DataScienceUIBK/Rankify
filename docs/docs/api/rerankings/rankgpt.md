# RankGPT

::: rankify.models.rankgpt
    options:
        show_source: true
        members: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google

## Atlas Cloud

`rankgpt-api` talks to any OpenAI-compatible endpoint. The `atlascloud-qwen` preset
sends requests to [Atlas Cloud](https://www.atlascloud.ai/docs)
(`https://api.atlascloud.ai/v1`, model `qwen/qwen3.5-flash`); get a key from the
[Atlas Cloud console](https://console.atlascloud.ai/api-keys).

```python
import os
from rankify.models.reranking import Reranking

reranker = Reranking(
    method="rankgpt-api",
    model_name="atlascloud-qwen",
    api_key=os.environ["ATLASCLOUD_API_KEY"],
)
```

Any other Atlas Cloud model can be used by passing its id with `endpoint`, e.g.
`model_name="deepseek-ai/deepseek-v4-flash", endpoint="https://api.atlascloud.ai/v1"`.

## MartLLM

The `martllm-deepseek` preset sends requests to [MartLLM](https://martllm.com/docs)
(`https://api.martllm.com/v1`, model `deepseek/deepseek-v4-flash`), an OpenAI-compatible
API with one prepaid key for many open-weight chat models; get a key from
[MartLLM keys](https://martllm.com/dashboard/keys).

```python
import os
from rankify.models.reranking import Reranking

reranker = Reranking(
    method="rankgpt-api",
    model_name="martllm-deepseek",
    api_key=os.environ["MARTLLM_API_KEY"],
)
```

Any other chat model listed at `https://api.martllm.com/v1/models` can be used by passing
its id with `endpoint`, e.g.
`model_name="meta-llama/llama-3.3-70b-instruct", endpoint="https://api.martllm.com/v1"`.
