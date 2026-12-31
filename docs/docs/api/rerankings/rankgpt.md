# RankGPT

`rankgpt-api` talks to any OpenAI-compatible endpoint. The `atlascloud-qwen` preset
sends requests to [Atlas Cloud](https://www.atlascloud.ai/docs?utm_source=github&utm_medium=link&utm_campaign=Rankify)
(`https://api.atlascloud.ai/v1`, model `qwen/qwen3.5-flash`); get a key from the
[Atlas Cloud console](https://console.atlascloud.ai/api-keys?utm_source=github&utm_medium=link&utm_campaign=Rankify).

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

::: rankify.models.rankgpt
    options:
        show_source: true
        members: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
