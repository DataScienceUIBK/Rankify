import warnings
from collections import UserDict
from importlib import import_module
from importlib.util import find_spec

# What to install for a missing package, where that is not simply the package's own name
REQUIREMENTS = {
    "fastchat": "fschat[model_worker]",
    "llm_blender": "rankify[reranking]",
    "peft": "rankify[reranking]",
}


class RerankerMap(UserDict):
    """Maps a method to its reranker class, and imports the class only when it is looked up.

    Some rerankers need packages that a basic installation does not have. They must not
    keep the other rerankers from loading.
    """

    def __getitem__(self, method):
        reranker = super().__getitem__(method)
        if not isinstance(reranker, str):
            return reranker

        module, name = reranker.split(".")
        try:
            return getattr(import_module(f"rankify.models.{module}"), name)
        except ModuleNotFoundError as error:
            package = error.name.partition(".")[0]
            raise ImportError(
                f"Reranking method '{method}' needs the package '{error.name}'. "
                f'Install it with: pip install "{REQUIREMENTS.get(package, package)}"'
            ) from error


# method: "module in rankify.models.class"
METHOD_MAP = RerankerMap({
    "upr": "upr.UPR",
    "rankgpt-api": "rankgpt.RankGPT",
    "rankgpt": "rankgpt.RankGPT",
    "flashrank": "flashrank.FlashRanker",
    "monot5": "monot5.MonoT5",
    "rankt5": "rankt5.RankT5",
    "listt5": "listt5.ListT5",
    "inranker": "inranker.InRanker",
    "apiranker": "apiranker.APIRanker",
    "transformer_ranker": "transformer_ranker.TransformerRanker",
    "llm_layerwise_ranker": "llm_layerwise_ranker.LLMLayerWiseRanker",
    "blender_reranker": "blender_reranker.BlenderReranker",
    "splade_reranker": "splade_reranker.SpladeReranker",
    "sentence_transformer_reranker": "sentence_transformer_reranker.SentenceTransformerReranker",
    "colbert_ranker": "colbert_ranker.ColBERTReranker",
    "monobert": "monobert.MonoBERT",
    "llm2vec": "llm2vec_reranker.LLM2VecReranker",
    "twolar": "twolar.TWOLAR",
    "echorank": "echorank.EchoRankReranker",
    "duot5": "duot5.DuoT5",
    "rankllama": "rankllama_reranker.RankLLaMAReranker",
    "dear_reranker": "dear_reranker.DeARReranker",
    "incontext_reranker": "incontext_reranker.InContextReranker",
    "prp": "prp_reranker.PRPReranker",
    "prp-api": "prp_reranker.PRPReranker",
    "tart": "tart_reranker.TARTReranker",
    "rankgemma": "rankgemma_reranker.RankGemmaReranker",
    "rankmistral": "rankmistral_reranker.RankMistralReranker",
})

# These are only available when vLLM is installed
VLLM_METHODS = {
    "first_ranker": "first_reranker.FirstModelReranker",
    "lit5dist": "lit5_reranker.LiT5DistillReranker",
    "lit5score": "lit5_reranker.LiT5ScoreReranker",
    "vicuna_reranker": "vicuna_reranker.VicunaReranker",
    "zephyr_reranker": "zephyr_reranker.ZephyrReranker",
}

VLLM_AVAILABLE = find_spec("vllm") is not None
if VLLM_AVAILABLE:
    METHOD_MAP.update(VLLM_METHODS)
else:
    warnings.warn("vLLM is not installed. `FirstModelReranker`, `LiT5ScoreReranker`, `LiT5DistillReranker`, `VicunaReranker`, and `ZephyrReranker` will not be available.", UserWarning)
