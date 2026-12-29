from typing import List, Optional
from collections import Counter
from rankify.generator.models.base_rag_model import BaseRAGModel
from rankify.dataset.dataset import Document, Answer, Context
from rankify.generator.rag_methods.base_rag_method import BaseRAGMethod
from tqdm.auto import tqdm 

class SelfConsistencyRAG(BaseRAGMethod):
    """
    **SelfConsistencyRAG Method** for Retrieval-Augmented Generation.

    Implements the self-consistency technique for multi-step question answering.
    For each question, the model generates multiple answers with a Chain-of-Thought style prompt
    and aggregates them using majority vote or an optional reranker, improving reliability
    and robustness of the final answer.

    Attributes:
        model (BaseRAGModel): The RAG model instance used for generation.
        num_samples (int): Number of answer samples to generate per question (default: 5).
        reranker: Optional reranker instance for ranking generated answers.

    Methods:
        __init__(model, num_samples=5, reranker=None, **kwargs):
            Initializes the SelfConsistencyRAG method with the provided model, sample count, and optional reranker.
        answer_questions(documents: List[Document], custom_prompt=None, **kwargs) -> List[str]:
            Generates multiple answers for each document and aggregates by majority vote or reranker.

    References:
        - Wang et al. *Self-consistency improves chain of thought reasoning in language models*  
            [Paper](https://arxiv.org/abs/2203.11171)

    Example:
        ```python
        from rankify.dataset.dataset import Document, Question, Answer, Context
        from rankify.generator.generator import Generator
        import torch

        from rankify.models.sentence_transformer_reranker import SentenceTransformerReranker

        # Define question and answer placeholder
        question = Question("What is the largest Portuguese-speaking city in the world?")
        answers = Answer("")

        # Define contexts
        contexts = [
            Context(id=1, title="Portuguese Language Distribution", text=(
                "Portuguese is spoken in many countries, including Portugal, Brazil, Angola, Mozambique, and others. "
                "Among these, Brazil has the largest population of Portuguese speakers."), score=0.9),

            Context(id=2, title="Population Facts", text=(
                "Brazil has the most populous city in these countries."), score=0.8),

            Context(id=3, title="São Paulo vs Lisbon", text=(
                "São Paulo is the most populous city in Brazil. It is widely recognized as the largest Portuguese-speaking city in the world. "
                "In comparison, Lisbon, the capital of Portugal, has a much smaller population than São Paulo."), score=0.95),
        ]

        # Construct document
        doc = Document(question=question, answers=answers, contexts=contexts)

        generation_kwargs = dict(
            temperature=0.8,      # or even 1.0 for more diversity
            top_p=0.95,           # allow some randomness
            max_new_tokens=16,    # enough for a short answer
        )

        #Use a reranker if preferred over majority voting (optional)
        #reranker = SentenceTransformerReranker(method="sentence_transformer_reranker", model_name="all-MiniLM-L6-v2")

        generator = Generator(
            method="self-consistency-rag",
            model_name='meta-llama/Meta-Llama-3.1-8B-Instruct',
            backend="huggingface",
            torch_dtype=torch.float16,
            num_samples=10,  # Number of samples for self-consistency
            #reranker=reranker,  # Optional reranker for better answer selection
        )

        generated_answers = generator.generate([doc], **generation_kwargs)
        print(generated_answers) 
        ```

    Notes:
        - Generates multiple answers per question using the underlying model's sampling capabilities.
        - If a reranker is provided, uses it to select the best answer; otherwise, applies majority voting.
        - Suitable for reducing randomness and improving answer reliability in generative QA.
    """
    def __init__(self, model: BaseRAGModel, num_samples: int = 5, reranker=None, **kwargs):
        """
        Initialize the SelfConsistencyRAG method.

        Args:
            model (BaseRAGModel): The RAG model instance used for generation.
            num_samples (int, optional): Number of answer samples to generate per question (default: 5).
            reranker (optional): Reranker instance for ranking generated answers.
            **kwargs: Additional configuration parameters (unused).
        """
        super().__init__(model=model)
        self.num_samples = num_samples
        self.reranker = reranker  # Optional: pass a reranker instance

    def answer_questions(self, documents: List[Document], custom_prompt: Optional[str] = None, **kwargs) -> List[str]:
        """
        For each document, generate multiple answers and aggregate by majority vote or reranker.

        Args:
            documents (List[Document]): A list of Document objects containing questions and contexts.
            custom_prompt (str, optional): Custom prompt to override default prompt generation.
            **kwargs: Additional parameters for the model's generate method.

        Returns:
            List[str]: Aggregated answers for each document.

        Notes:
            - Uses the model's prompt generator to construct Chain-of-Thought style prompt.
            - Generates multiple answers per question using sampling and aggregates results.
            - If a reranker is provided, selects the best answer using reranking; otherwise, applies majority voting.
        """
        answers = []
        for document in tqdm(documents, desc="Answering questions", unit="q"):
            question = document.question.question
            contexts = [context.text for context in document.contexts]
            prompt = self.model.prompt_generator.generate_user_prompt(question, contexts, custom_prompt)

            # Generate multiple answers in one call
            sample_answers = self.model.generate(
                prompt=prompt,
                #do_sample=True,
                num_return_sequences=self.num_samples,
                **kwargs
            )

            # Ensure sample_answers is a list
            if isinstance(sample_answers, str):
                sample_answers = [sample_answers]

            print(f"Generated {len(sample_answers)} samples: {sample_answers}")

            if not sample_answers:
                answers.append("")
                continue

            # Use reranker if provided, otherwise majority vote
            if self.reranker:
                # Rank candidate answers as Contexts in one Document: Rankify
                # rerankers reorder doc.contexts and leave the documents list intact.
                candidates = list(dict.fromkeys(ans.strip() for ans in sample_answers if ans.strip()))
                if not candidates:
                    answers.append("")
                    continue
                if len(candidates) == 1:
                    answers.append(candidates[0])
                    continue
                candidate_doc = Document(
                    question=document.question,
                    answers=Answer(answers=[]),
                    contexts=[
                        Context(id=str(idx), title="", text=ans)
                        for idx, ans in enumerate(candidates)
                    ],
                )
                reranked = self.reranker.rank([candidate_doc])
                ranked_doc = reranked[0] if reranked else candidate_doc
                ranked_contexts = ranked_doc.reorder_contexts or ranked_doc.contexts
                answers.append(ranked_contexts[0].text)
            else:
                # Majority vote (with normalization)
                def normalize(text):
                    return text.strip()
                normalized = [normalize(ans) for ans in sample_answers]
                most_common, _ = Counter(normalized).most_common(1)[0]
                answers.append(most_common)
        return answers