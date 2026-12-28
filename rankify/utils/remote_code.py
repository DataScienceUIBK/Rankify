"""Decide when a model may run Python code from its Hugging Face repository.

Loading with ``trust_remote_code=True`` imports and runs the ``.py`` files a
model repository names in its ``config.json`` (``auto_map``). Rankify leaves
it off unless the caller asks for it, with one exception: the built-in models
listed below cannot be loaded correctly without their own code, so they get it
by default. An explicit ``trust_remote_code=True`` or ``False`` always wins.

Without their code, some of these models fail to load. Others (the jina v1
rerankers and ReasonIR) load silently as the plain ``bert`` or ``llama``
architecture and return wrong scores, which is why a clear default matters.
"""

from typing import Optional

# Repositories that Rankify's model tables or retriever defaults name and whose
# config.json maps the class being loaded to code in a Hub repository.
BUILTIN_REMOTE_CODE_MODELS = frozenset(
    {
        # transformer_ranker
        "jinaai/jina-reranker-v1-tiny-en",
        "jinaai/jina-reranker-v1-turbo-en",
        "jinaai/jina-reranker-v2-base-multilingual",
        # llm_layerwise_ranker
        "BAAI/bge-reranker-v2-minicpm-layerwise",
        "BAAI/bge-reranker-v2.5-gemma2-lightweight",
        # ReasonIRRetriever default checkpoint
        "reasonir/ReasonIR-8B",
        # DiverDenseRetriever model_id="nomic" and the default for model_id="m2"
        "nomic-ai/nomic-embed-text-v1",
        "togethercomputer/m2-bert-80M-32k-retrieval",
    }
)


def resolve_trust_remote_code(model_name: Optional[str], trust_remote_code: Optional[bool] = None) -> bool:
    """Return whether ``model_name`` may run code from its repository.

    Args:
        model_name: The Hugging Face repository id (or path) that will be loaded.
        trust_remote_code: The caller's explicit choice, or ``None`` if they made none.

    Returns:
        The caller's choice when given; otherwise ``True`` only for a built-in
        model listed in ``BUILTIN_REMOTE_CODE_MODELS``.
    """
    if trust_remote_code is not None:
        return bool(trust_remote_code)
    return model_name in BUILTIN_REMOTE_CODE_MODELS
