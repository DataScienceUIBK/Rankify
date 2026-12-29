import os
import json
from typing import List
import torch
from tqdm import tqdm
from rankify.dataset.dataset import Document
from rankify.generator.models.base_rag_model import BaseRAGModel
from rankify.generator.rag_methods.base_rag_method import BaseRAGMethod
from transformers import AutoConfig

class InContextRALMRAG(BaseRAGMethod):
    """
    **In-Context Retrieval-Augmented Language Model (RALM) Generator**.


    This class implements **In-Context Retrieval-Augmented Language Models (RALM)** for **context-aware text generation**.
    It **integrates retrieved passages** into the input prompt for **few-shot learning**, improving response quality.

    Attributes:
        model (BaseRAGModel): The underlying RAG model used for generation.
        tokenizer: Tokenizer associated with the model.
        device (str): Device used for inference (`'cuda'` or `'cpu'`).
        cache_dir (str): Directory to store downloaded models and cache files.
        num_docs (int): Number of retrieved contexts to include in the prompt (default: 1).
        max_length (int): Maximum number of tokens the model can process.
        max_tokens_to_generate (int): Maximum number of tokens the model generates in response.

    Methods:
        _build_qa_prompt(example): Constructs a QA prompt with retrieved passages for in-context learning.
        _prepare_dataloader(documents): Converts Document objects into a dataset formatted for RALM.
        answer_questions(documents, custom_prompt=None): Generates answers for a list of documents using RALM.

    References:
        - **Ram et al.** *In-Context Retrieval-Augmented Language Models*  
          [Paper](https://arxiv.org/abs/2302.00083)

    See Also:
        - `BaseRAGMethod`: Parent class for RAG techniques.
        - Few-Shot Learning: This method leverages retrieved passages for in-context QA.

    Example:
        ```python
        from rankify.dataset.dataset import Document, Question, Answer, Context
        from rankify.generator.generator import Generator

        # Sample question and contexts
        question = Question("What is the capital of France?")
        answers=Answer('')
        contexts = [
            Context(id=1, title="France", text="The capital of France is Paris.", score=0.9),
            Context(id=2, title="Germany", text="Berlin is the capital of Germany.", score=0.5)
        ]

        # Create a Document
        doc = Document(question=question, answers= answers, contexts=contexts)

        # Initialize Generator (e.g., Meta Llama, with huggingface backend)
        generator = Generator(method="in-context-ralm", model_name='meta-llama/Meta-Llama-3.1-8B-Instruct', backend="huggingface")

        # Generate answer
        generated_answers = generator.generate([doc])
        print(generated_answers)  # Output: ["Paris"]
        ```

    Notes:
        - RALM dynamically integrates retrieved passages to guide response generation.
        - Optimized for retrieval-augmented question answering (RAG).
        - Prompts are constructed to encourage factual, concise answers suitable for evaluation and comparison.
    """

    CACHE_DIR = os.environ.get("RERANKING_CACHE_DIR", "./cache")

    def __init__(self, model:BaseRAGModel, **kwargs):
        """
        Initializes the RALM Generator.

        Args:
            method (str): The generator type (`"in-context-ralm"`).
            model_name (str): The name of the pre-trained RALM model (e.g., `"meta-llama/Llama-3.1-8B"`).
            **kwargs: Additional parameters for model configuration.

        Example:
            ```python
            generator = InContextRALMGenerator(method="in-context-ralm", model_name="meta-llama/Llama-3.1-8B")
            ```
        """
        self.base_rag_model = model
        self.model = model.model
        self.tokenizer = model.tokenizer
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.cache_dir = self.CACHE_DIR
        self.num_docs = kwargs.get("num_docs", 1)  # Default: 1 supporting document



        self.tokenizer.pad_token = self.tokenizer.eos_token

        self.config = AutoConfig.from_pretrained(model.model_name)

        # Set generation parameters
        self.max_length = self.config.n_positions if hasattr(self.config, "n_positions") else self.config.max_position_embeddings
        self.max_tokens_to_generate = kwargs.get("max_tokens_to_generate", 10)


    def _prepare_dataloader(self, documents: list[Document]):
        """
        Converts `Document` objects into a dataset **formatted for RALM**.

        Args:
            documents (List[Document]): A list of documents with **queries and retrieved contexts**.

        Returns:
            list: A list of dictionaries formatted for in-context learning.

        Example:
            ```python
            dataset = generator._prepare_dataloader(documents)
            ```
        """
        examples = []
        for doc in documents:
            example = {
                "question": doc.question.question,
                "answers": doc.answers.answers,
                "ctxs": [{"title": ctx.title, "text": ctx.text, "score": ctx.score} for ctx in doc.contexts]
            }
            examples.append(example)

        return examples

    def _tokenize_prompt(self, question: str, context_strs: List[str], custom_prompt):
        prompt = self.base_rag_model.prompt_generator.generate_user_prompt(
            question=question,
            contexts=context_strs,
            custom_prompt=custom_prompt,
        )
        # Disable tokenizer right-truncation so fitting drops or shortens
        # contexts instead of cutting off the prompt's tail.
        return self.tokenizer(prompt, return_tensors="pt", padding=True, truncation=False)

    def _shorten_text_to_fit(self, text: str, tokenize_with_text, max_prompt_length: int):
        if hasattr(self.tokenizer, "encode") and hasattr(self.tokenizer, "decode"):
            token_ids = self.tokenizer.encode(text, add_special_tokens=False)
            hi = len(token_ids)

            def render(k: int) -> str:
                return self.tokenizer.decode(token_ids[:k], skip_special_tokens=True)
        else:
            words = text.split()
            hi = len(words)

            def render(k: int) -> str:
                return " ".join(words[:k])

        lo = 0
        best = None
        while lo <= hi:
            mid = (lo + hi) // 2
            tokenized = tokenize_with_text(render(mid))
            if tokenized.input_ids.shape[-1] <= max_prompt_length:
                best = tokenized
                lo = mid + 1
            else:
                hi = mid - 1
        return best

    def _fit_prompt_tokens(self, question: str, ctxs: list[dict], custom_prompt, max_prompt_length: int):
        selected = ctxs[:self.num_docs]
        context_strs = [f"{ctx['title']}\n\n{ctx['text']}" for ctx in selected]

        tokenized = self._tokenize_prompt(question, context_strs, custom_prompt)
        if tokenized.input_ids.shape[-1] <= max_prompt_length or not context_strs:
            return tokenized

        # Drop the lowest-ranked contexts first so instructions, question,
        # top-ranked passages, and trailing cue ("Answer:") stay intact.
        for keep in range(len(context_strs) - 1, 0, -1):
            tokenized = self._tokenize_prompt(question, context_strs[:keep], custom_prompt)
            if tokenized.input_ids.shape[-1] <= max_prompt_length:
                return tokenized

        # A single context still overflows; shorten only its text while keeping the title.
        title = selected[0]["title"]
        text = selected[0]["text"]
        tokenized_title_only = self._tokenize_prompt(question, [f"{title}\n\n"], custom_prompt)
        if tokenized_title_only.input_ids.shape[-1] <= max_prompt_length:
            fitted = self._shorten_text_to_fit(
                text,
                lambda short_text: self._tokenize_prompt(
                    question, [f"{title}\n\n{short_text}"], custom_prompt
                ),
                max_prompt_length,
            )
            return fitted if fitted is not None else tokenized_title_only

        return self._tokenize_prompt(question, [], custom_prompt)

    def answer_questions(self, documents: List[Document], custom_prompt=None) -> List[str]:
        """
        Generates answers for **a list of documents** using RALM.

        Args:
            documents (List[Document]): A list of documents with **queries and retrieved contexts**.

        Returns:
            List[str]: A list of generated answers.
        """
        max_prompt_length = self.max_length - self.max_tokens_to_generate
        if max_prompt_length <= 0:
            raise ValueError(
                f"max_tokens_to_generate ({self.max_tokens_to_generate}) must be smaller "
                f"than max_length ({self.max_length})."
            )

        eval_dataset = self._prepare_dataloader(documents)

        results = []
        for example in tqdm(eval_dataset, desc="Answering questions", unit="q"):
            tokenized_input = self._fit_prompt_tokens(
                question=example["question"],
                ctxs=example["ctxs"],
                custom_prompt=custom_prompt,
                max_prompt_length=max_prompt_length,
            )
            input_ids = tokenized_input.input_ids.to(self.device)
            attention_mask = tokenized_input.attention_mask.to(self.device)  # Extract attention mask

            if input_ids.shape[-1] > max_prompt_length:
                input_ids = input_ids[..., -max_prompt_length:]
                attention_mask = attention_mask[..., -max_prompt_length:]

            prompt_length = input_ids.shape[-1]
            with torch.no_grad():
                outputs = self.model.generate(input_ids, attention_mask=attention_mask, max_new_tokens=self.max_tokens_to_generate,  pad_token_id=self.tokenizer.pad_token_id )

            # Decode only newly generated tokens so prompt truncation or
            # tokenizer normalization never shifts the answer slice.
            is_encoder_decoder = bool(getattr(getattr(self.model, "config", None), "is_encoder_decoder", False))
            generated_ids = outputs[0] if is_encoder_decoder else outputs[0][prompt_length:]
            answer = self.tokenizer.decode(generated_ids.cpu(), skip_special_tokens=True).split("\n")[0].strip()

            results.append(answer)

        return results

