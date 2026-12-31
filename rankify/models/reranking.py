from rankify.dataset.dataset import Document

from rankify.utils.pre_defind_models import HF_PRE_DEFIND_MODELS
from rankify.utils.pre_defined_methods import METHOD_MAP

# The model of a method that is given none. Methods that are missing here choose one themselves.
DEFAULT_MODELS = {
    "flashrank": "ms-marco-MiniLM-L-12-v2",
    "transformer_ranker": "ms-marco-MiniLM-L-12-v2",
    "monot5": "monot5-base-msmarco",
    "duot5": "duot5-base-msmarco",
    "rankt5": "rankt5-base",
    "listt5": "listt5-base",
    "inranker": "inranker-small",
    "upr": "t5-base",
    "colbert_ranker": "colbertv2.0",
    "splade_reranker": "splade-cocondenser",
    "sentence_transformer_reranker": "all-MiniLM-L6-v2",
    "blender_reranker": "PairRM",
    "llm_layerwise_ranker": "bge-multilingual-gemma2",
    "rankllama": "rankllama-v1-7b-lora-passage",
    "dear_reranker": "dear-3b-reranker-ce-v1",
    "rankgpt": "llamav3.1-8b",
    "prp": "llamav3.1-8b",
    "incontext_reranker": "llamav3.1-8b",
    "rankgemma": "gemma-2-2b",
    "rankmistral": "mistral-7b",
    "first_ranker": "First-Model",
    "lit5dist": "LiT5-Distill-base",
    "lit5score": "LiT5-Score-base",
    "vicuna_reranker": "rank_vicuna_7b_v1",
    "zephyr_reranker": "rank_zephyr_7b_v1_full",
}

# Paid services, so the user has to choose
API_METHODS = ("apiranker", "rankgpt-api", "prp-api")


class Reranking:
    """
    A class for reranking documents using different ranking models.

    Attributes:
        method (str): The name of the reranking method to be used.
        model (str): The name of the model used for reranking.
        api_key (str, optional): An optional API key for accessing remote models or services.
        ranker (BaseRanking): An instance of a ranking model used for reranking.
    """
    def __init__(self, method: str= None, model_name: str= None, api_key: str = None , **kwargs):
        """
        Initializes a Reranking instance.

        Args:
            method (str, optional): The name of the reranking method to be used. Defaults to None.
            model_name (str, optional): The name of the model to be used for reranking. Defaults to the
                model in `DEFAULT_MODELS`. API methods need a name.
            api_key (str, optional): An optional API key for accessing remote models or services. Defaults to None.
            **kwargs: Additional arguments passed to the reranking model.

        Example:
            ```python
            model = Reranking(method="listt5", model_name="listt5-base")
            ```
        """
        self.method = method
        self.api_key= api_key
        self.kwargs = kwargs
        self.model = model_name or self._default_model()
        self.ranker = self.initialize()

    def _default_model(self):
        """Returns the name of the model to use when none is given, or None if the reranker chooses."""
        if self.method in API_METHODS:
            names = ", ".join(HF_PRE_DEFIND_MODELS[self.method])
            raise ValueError(f"'{self.method}' needs a model_name, for example one of: {names}")
        if self.kwargs.get("model_dir"):  # FlashRank reads the model from this folder
            return None
        return DEFAULT_MODELS.get(self.method)

    def initialize(self):
        """
        Initializes the ranking model based on the specified method and model name.

        Returns:
            BaseRanking: An instance of a ranking model.

        Raises:
            ValueError: If the specified ranking method is not supported.

        Example:
            ```python
            model = Reranking(method="listt5", model_name="listt5-base")
            ranker = model.initialize()
            ```
        """
        
        if self.model not in HF_PRE_DEFIND_MODELS[self.method]:
            model_name= self.model
        else:
            model_name= HF_PRE_DEFIND_MODELS[self.method][self.model]

        if self.method in METHOD_MAP:
            return METHOD_MAP[self.method](method=self.method,model_name=model_name, api_key=self.api_key, **self.kwargs)
        else:
            raise ValueError(f"Ranking method {self.method} is not supported or installed. please install the full version of Rankify")

    def rank(self, documents: list[Document]):
        """
        Reranks a list of documents using the specified ranking model.

        Args:
            documents (list[Document]): A list of Document instances that need to be reranked.

        Returns:
            list[Document]: The reranked list of Document instances.

        Example:
            ```python
            question = Question("When did Thomas Edison invent the light bulb?")
            answers = Answer(["1879"])
            contexts = [
                Context(text="Lightning strike at Seoul National University", id=1),
                Context(text="Thomas Edison invented the light bulb in 1879", id=5)
            ]
            document = Document(question=question, answers=answers, contexts=contexts)
            model = Reranking(method="listt5", model_name="listt5-base")
            model.rank([document])
            ```
        """
        return self.ranker.rank(documents=documents)