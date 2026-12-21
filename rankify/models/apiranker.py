from typing import List
from rankify.models.base import BaseRanking
from rankify.dataset.dataset import Document, Context
from rankify.utils.pre_defind_models import (
    URL,
    API_DOCUMENT_KEY_MAPPING,
    API_RETURN_DOCUMENTS_KEY_MAPPING,
    API_RESULTS_KEY_MAPPING,
    API_SCORE_KEY_MAPPING
)
import requests
import json
import copy
from tqdm import tqdm  # Import tqdm for progress tracking

# The AssetFeed rerank endpoint accepts at most 100 documents per request.
ASSETFEED_MAX_DOCUMENTS = 100


def _is_valid_index(index, size: int) -> bool:
    return isinstance(index, int) and not isinstance(index, bool) and 0 <= index < size


def _reordered_copies(contexts: List[Context], ranked) -> List[Context]:
    """
    Returns copies of ``contexts`` in the API's order, carrying the API's scores.

    The originals are not modified, so ``document.contexts`` keeps its retrieval scores.
    ``ranked`` holds ``(index, score)`` pairs; repeated or out-of-range indices are ignored.
    Contexts the API did not return follow the ranked ones with their retrieval scores.
    """
    reordered, used = [], set()
    for index, score in ranked:
        if not _is_valid_index(index, len(contexts)) or index in used:
            continue
        used.add(index)
        context = copy.deepcopy(contexts[index])
        context.score = score
        reordered.append(context)
    reordered += [copy.deepcopy(context) for i, context in enumerate(contexts) if i not in used]
    return reordered


class APIRanker(BaseRanking):
    """
    A ranking model that leverages external API-based ranking services.

    This class interacts with various API providers (e.g., `cohere`, `jina`, `voyage`, `mixedbread.ai`, `assetfeed`)
    to perform re-ranking of retrieved passages based on query relevance.

    Attributes:
        model_name (str): The model used for ranking by the API provider.
        api_key (str): The API key to access the ranking service.
        api_provider (str): The name of the API provider (e.g., `"cohere"`, `"jina"`, `"voyage"`).
        url (str): The API endpoint URL.
        headers (dict): The headers required for making API requests.

    Raises:
        ValueError: If the specified API provider is not supported.

    References:
        - API Providers: [`Cohere`](https://cohere.com), [`Jina`](https://jina.ai), [`Voyage`](https://voyage.ai)
    """

    def __init__(self, method: str, model_name: str, api_key: str, **kwargs):
        """
        Initializes an APIRanker instance.

        Args:
            method (str): The ranking method.
            model_name (str): The model name for the API provider.
            api_key (str): The API key for the service.

        Raises:
            ValueError: If the specified API provider is not supported.

        Example:
            ```python
            from rankify.models.reranking import Reranking
            question = Question("Who discovered gravity?")
            contexts = [
                Context(text="Gravity was discovered by Newton", id=1),
                Context(text="Newton was a physicist", id=2)
            ]
            document = Document(question=question, contexts=contexts)
            
            model = Reranking(method="apiranker", model_name="cohere", api_key="your-api-key")
            ranked_docs = model.rank([document])
            ```
        """
        if model_name in URL:
            self.model_name = URL[model_name]['model_name']
            self.url = URL[model_name]['url']
        else:
            self.model_name = model_name
            self.url = kwargs.get("endpoint", None)

        self.api_key = api_key
        self.api_provider = model_name.lower()
        
        
        if not self.url:
            raise ValueError(f"Unsupported API provider: {self.api_provider}")

        self.headers = {
            "accept": "application/json",
            "content-type": "application/json",
            "Authorization": f"Bearer {self.api_key}",
        }

    def rank(self, documents: List[Document]) -> List[Document]:
        """
        Reranks the contexts within each document based on their relevance to the document's query.

        Args:
            documents (List[Document]): The documents whose contexts need to be ranked.

        Returns:
            List[Document]: The documents with reordered contexts.

        Example:
            ```python
            from rankify.models.reranking import Reranking
            question = Question("When was the light bulb invented?")
            contexts = [
                Context(text="Thomas Edison invented the light bulb in 1879", id=1),
                Context(text="Electricity was discovered earlier", id=2)
            ]
            document = Document(question=question, contexts=contexts)
            
            model = Reranking(method="apiranker", model_name="voyage", api_key="your-api-key")
            ranked_docs = model.rank([document])
            ```
        """
        for doc in tqdm(documents, desc="Reranking Documents"):
            if self.api_provider == "assetfeed":
                self._rank_assetfeed(doc)
                continue
            query = doc.question.question
            payload = self._format_payload(query, doc.contexts)
            response = requests.post(self.url, headers=self.headers, data=payload)
            if not response.ok:
                # Surface the provider's message (e.g. an invalid API key) instead of a parsing error.
                raise requests.HTTPError(
                    f"{self.api_provider} rerank request failed with HTTP {response.status_code}: "
                    f"{response.text[:500]}",
                    response=response,
                )
            response_data = response.json()
            self._parse_response(response_data, doc)
        
        return documents

    def _rank_assetfeed(self, document: Document) -> None:
        """
        Reranks one document with the AssetFeed API.

        The API returns ``{"results": [{"index", "relevance_score"}]}`` without the
        document text, so results are mapped back by index. Only the first
        ``ASSETFEED_MAX_DOCUMENTS`` contexts are sent; any further contexts keep their
        order and are appended after the ranked ones.
        """
        sent = document.contexts[:ASSETFEED_MAX_DOCUMENTS]
        if not sent:
            return
        payload = {
            "model": self.model_name,
            "query": document.question.question,
            "documents": [context.text for context in sent],
            "top_n": len(sent),
        }
        response = requests.post(self.url, headers=self.headers, data=json.dumps(payload))
        response.raise_for_status()
        results = response.json().get("results", [])

        ranked = [(result.get("index"), result.get("relevance_score", 0.0)) for result in results]
        rest = [copy.deepcopy(context) for context in document.contexts[ASSETFEED_MAX_DOCUMENTS:]]
        document.reorder_contexts = _reordered_copies(sent, ranked) + rest

    def _format_payload(self, query: str, contexts: List[Context]) -> str:
        """
        Prepares the payload for the API request for a single document.

        Args:
            query (str): The query string.
            contexts (List[Context]): The contexts of a single document.

        Returns:
            str: The JSON payload.

        Example:
            ```python
            payload = model._format_payload("What is AI?", [Context("AI is artificial intelligence.", id=1)])
            print(payload)  # {"model": ..., "query": ..., "documents": ...}
            ```
        """
        top_key = "top_n" if self.api_provider not in ["voyage", "mixedbread.ai"] else "top_k"
        documents_key = API_DOCUMENT_KEY_MAPPING.get(self.api_provider, "documents")
        return_documents_key = API_RETURN_DOCUMENTS_KEY_MAPPING.get(self.api_provider, "return_documents")
        payload = {
            "model": self.model_name,
            "query": query,
            documents_key: [context.text for context in contexts],
            top_key: len(contexts),
        }
        # Cohere's v2 rerank endpoint has no return_documents parameter.
        if self.api_provider != "cohere":
            payload[return_documents_key] = True
        return json.dumps(payload)

    def _parse_response(self, response: dict, document: Document) -> None:
        """
        Parses the API response into ``document.reorder_contexts``.

        The reranked contexts are copies carrying the API's scores; ``document.contexts``
        keeps its retrieval scores.

        Args:
            response (dict): The API response data.
            document (Document): The document whose contexts are being ranked.

        Returns:
            None

        Example:
            ```python
            response = {
                "results": [
                    {"document": {"text": "Newton discovered gravity."}, "relevance_score": 0.98},
                    {"document": {"text": "Einstein developed relativity."}, "relevance_score": 0.75}
                ]
            }
            model._parse_response(response, document)
            ```
        """
        results_key = API_RESULTS_KEY_MAPPING.get(self.api_provider, "results")
        score_key = API_SCORE_KEY_MAPPING.get(self.api_provider, "relevance_score")
        
        results = response.get(results_key) if isinstance(response, dict) else response
        if not isinstance(results, list):
            raise ValueError(f"Unexpected {self.api_provider} rerank response: {str(response)[:500]}")

        # Map each result to the index of its context
        ranked, claimed = [], set()
        for result in results:
            index = result.get("index")

            # Cohere and Mixedbread do not echo the document text, so map by index
            if not _is_valid_index(index, len(document.contexts)):
                # Fall back to matching by text when the result has no index
                if self.api_provider == "voyage":
                    text = result.get("document", {})
                else:
                    text = result.get("document", {}).get("text", "")
                index = next(
                    (i for i, context in enumerate(document.contexts) if i not in claimed and context.text == text),
                    None,
                )

            if index is not None:
                claimed.add(index)
                ranked.append((index, result.get(score_key, 0.0)))

        # Contexts the response did not return are kept after the ranked ones, so none is dropped.
        document.reorder_contexts = _reordered_copies(document.contexts, ranked)
