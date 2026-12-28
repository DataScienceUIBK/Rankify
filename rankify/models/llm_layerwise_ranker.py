from typing import Union, List, Optional
from rankify.models.base import BaseRanking
from rankify.dataset.dataset import Document
from transformers import AutoModelForCausalLM, AutoTokenizer

from rankify.utils.helper import get_device,get_dtype
from rankify.utils.remote_code import resolve_trust_remote_code
import torch
from tqdm import tqdm  # Import tqdm for progress tracking
import copy
from transformers import AutoConfig
from transformers import AutoModel

class LLMLayerWiseRanker(BaseRanking):
    """
    Implements **LLM Layer-Wise Reranking**, a **zero-shot ranking approach** using large language models (LLMs).


    This method performs **layer-wise scoring** of query-passage pairs, leveraging **self-knowledge distillation** to 
    enhance ranking performance across **multiple granularities**.

    References:
        - **Li et al. (2023)**: *Making Large Language Models A Better Foundation For Dense Retrieval*.
          [Paper](https://arxiv.org/abs/2312.15503)
        - **Chen et al. (2024)**: *BGE M3-Embedding: Multi-Lingual, Multi-Functionality, Multi-Granularity Text Embeddings Through Self-Knowledge Distillation*.
          [Paper](https://arxiv.org/abs/2402.03216)

    Attributes:
        model_name (str): The **name of the pre-trained model** used for reranking.
        max_sequence_length (int): The **maximum token length** of the input sequence (default: `512`).
        device (torch.device): The **device (CPU/GPU)** on which the model runs.
        dtype (torch.dtype): The **tensor data type** for model inference.
        batch_size (int): The **batch size** for processing query-passage pairs.
        tokenizer (AutoTokenizer): **Tokenizer** for the model.
        model (AutoModelForCausalLM): The **transformer-based LLM model** for reranking.
        prompt (str): The **default prompt template** used for ranking.
        params (dict): **Model-specific configuration parameters**.

    Example:
        ```python
        from rankify.dataset.dataset import Document, Question, Context
        from rankify.models.reranking import Reranking

        # Define a query and contexts
        question = Question("What are the effects of climate change?")
        contexts = [
            Context(text="Rising temperatures are causing ice caps to melt.", id=0),
            Context(text="Many species face extinction due to habitat loss.", id=1),
            Context(text="Ocean acidification is increasing.", id=2),
        ]
        document = Document(question=question, contexts=contexts)

        # Initialize LLM Layer-Wise Ranker
        model = Reranking(method='llm_layerwise_ranker', model_name='bge-multilingual-gemma2')
        model.rank([document])

        # Print reordered contexts
        print("Reordered Contexts:")
        for context in document.reorder_contexts:
            print(context.text)
        ```
    """
    
    # Class-level constants
    PROMPTS = {
        "BAAI/bge-reranker-v2.5-gemma2-lightweight": "Given a query A and a passage B, determine whether the passage contains an answer to the query by providing a prediction of either 'Yes' or 'No'.",
        "default": "Given a query A and a passage B, determine whether the passage contains an answer to the query by providing a prediction of either 'Yes' or 'No'.",
    }

    DEFAULT_PARAMS = {
        "default": {},
        "BAAI/bge-multilingual-gemma2": {},
        "BAAI/bge-reranker-v2-gemma": {},
        "BAAI/bge-reranker-v2-minicpm-layerwise": {"cutoff_layers": [28]},
        "BAAI/bge-reranker-v2.5-gemma2-lightweight": {
            "cutoff_layers": [28],
            "compress_ratio": 2,
            "compress_layer": [24, 40],
        },
    }

    def __init__(
        self, method = None, model_name = None, api_key = None, **kwargs):
        """
        Initializes the **LLM Layer-Wise Ranker**.

        Args:
            method (str, optional): The **reranking method name**.
            model_name (str, optional): The **name of the pre-trained model** (default: `"BAAI/bge-reranker-v2.5-gemma2-lightweight"`).
            api_key (str, optional): API key for **authentication** (if needed).
            kwargs (dict): Additional configuration arguments (e.g., `max_sequence_length`, `batch_size`, `device`, `dtype`,
                `trust_remote_code`; the latter defaults to `True` only for built-in models that need it).
        """
        
        max_sequence_length= kwargs.get("max_sequence_length", 1024)
        device = kwargs.get("device", "cuda")
        self.device = get_device(device)
        self.batch_size = kwargs.get("batch_size", 4)
        self.cutoff_layer =  kwargs.get("cutoff_layer", None)
        self.compress_ratio = kwargs.get("compress_ratio", None)  
        self.compress_layer =  kwargs.get("compress_layer", None)  
        self.prompt =  kwargs.get("prompt", None)  

        self.model_name = model_name
        
        self.dtype = get_dtype( kwargs.get("dtype", torch.float16), self.device)
        self.trust_remote_code = resolve_trust_remote_code(model_name, kwargs.get("trust_remote_code"))

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name,
            trust_remote_code=self.trust_remote_code,
        )
        self.max_sequence_length = max_sequence_length
        self.tokenizer.model_max_length = self.max_sequence_length
        self.tokenizer.padding_side = "right"


        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            trust_remote_code=self.trust_remote_code,
            torch_dtype=self.dtype,
        ).to(self.device)
        self.model.eval()

         # Create params dict based on specified values or defaults
        params = {}
        if self.cutoff_layer is not None:
            params["cutoff_layers"] = self.cutoff_layer
        if self.compress_ratio is not None:
            params["compress_ratio"] = self.compress_ratio
        if self.compress_layer is not None:
            params["compress_layer"] = self.compress_layer
        if not params:
            params = self.DEFAULT_PARAMS.get(model_name, self.DEFAULT_PARAMS["default"])
        self.params = params

        self.prompt = self.prompt
        if self.prompt is None:
            self.prompt = self.PROMPTS.get(model_name, self.PROMPTS["default"])

    def _get_inputs(self, pairs, max_sequence_length: int):
        prompt = self.prompt
        sep = "\n"
        prompt_inputs = self.tokenizer(
            prompt, return_tensors=None, add_special_tokens=False
        )["input_ids"]
        sep_inputs = self.tokenizer(sep, return_tensors=None, add_special_tokens=False)[
            "input_ids"
        ]
        inputs, query_lengths, prompt_lengths = [], [], []
        for query, passage in pairs:
            query_inputs = self.tokenizer(
                f"A: {query}",
                return_tensors=None,
                add_special_tokens=False,
                max_length=max_sequence_length * 3 // 4,
                truncation=True,
            )
            passage_inputs = self.tokenizer(
                f"B: {passage}",
                return_tensors=None,
                add_special_tokens=False,
                max_length=max_sequence_length,
                truncation=True,
            )
            item = self.tokenizer.prepare_for_model(
                [self.tokenizer.bos_token_id] + query_inputs["input_ids"],
                sep_inputs + passage_inputs["input_ids"],
                truncation="only_second",
                max_length=max_sequence_length,
                padding=False,
                return_attention_mask=False,
                return_token_type_ids=False,
                add_special_tokens=False,
            )
            item["input_ids"] = item["input_ids"] + sep_inputs + prompt_inputs
            item["attention_mask"] = [1] * len(item["input_ids"])
            inputs.append(item)
            query_lengths.append(1 + len(query_inputs["input_ids"]) + len(sep_inputs))
            prompt_lengths.append(len(sep_inputs) + len(prompt_inputs))

        encoded = self.tokenizer.pad(
            inputs,
            padding=True,
            max_length=max_sequence_length + len(sep_inputs) + len(prompt_inputs),
            pad_to_multiple_of=8,
            return_tensors="pt",
        )
        return encoded, query_lengths, prompt_lengths

    @staticmethod
    def _last_token(logits: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        # Inputs are padded on the right, so the last token differs per row.
        last = attention_mask.sum(dim=1).long() - 1
        rows = torch.arange(logits.shape[0], device=logits.device)
        return logits[rows, last.to(logits.device)]

    def _score_batch(self, pairs) -> List[float]:
        inputs, query_lengths, prompt_lengths = self._get_inputs(
            pairs, max_sequence_length=self.max_sequence_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        params = dict(self.params)
        if params.get("compress_ratio") is not None:
            # Token compression needs to know where the passage starts and ends.
            params["query_lengths"] = query_lengths
            params["prompt_lengths"] = prompt_lengths

        outputs = self.model(**inputs, return_dict=True, **params)

        if isinstance(outputs.logits, (tuple, list)):
            # Layerwise models return one (batch, seq_len) score tensor per layer.
            # Compression shortens the sequence, so prefer the masks it returns.
            masks = getattr(outputs, "attention_masks", None)
            mask = masks[-1] if masks is not None else inputs["attention_mask"]
            scores = self._last_token(outputs.logits[-1], mask)
        else:
            # Causal LM rerankers score a pair by the logit of "Yes".
            yes_id = self.tokenizer("Yes", add_special_tokens=False)["input_ids"][0]
            scores = self._last_token(outputs.logits, inputs["attention_mask"])[:, yes_id]

        return scores.float().cpu().tolist()

    @torch.no_grad()
    def rank(self, documents: List[Document]) -> List[Document]:
        """
        Reranks each document's **contexts** using the **LLM Layer-Wise Ranking approach**.

        Args:
            documents (List[Document]): A list of **Document** instances containing contexts to rerank.

        Returns:
            List[Document]: The reranked list of **Document** instances with updated `reorder_contexts`.
        """
        for doc in tqdm(documents, desc="Reranking Documents"):
            query = doc.question.question
            pairs = [(query, context.text) for context in doc.contexts]
            batched_pairs = [
                pairs[i : i + self.batch_size] for i in range(0, len(pairs), self.batch_size)
            ]
            scores = []

            for batch in batched_pairs:
                scores.extend(self._score_batch(batch))

            # Assign scores and reorder
            contexts = copy.deepcopy(doc.contexts)
            for context, score in zip(contexts, scores):
                context.score = score
            
            doc.reorder_contexts = sorted(contexts, key=lambda x: x.score, reverse=True)

        return documents


    @torch.inference_mode()
    def score(self, query: str, doc: str) -> float:
        return self._score_batch([(query, doc)])[0]
