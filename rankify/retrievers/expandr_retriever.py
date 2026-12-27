"""ExpandR aligned query-expansion dense retriever for Rankify.

Implements ExpandR ("ExpandR: Teaching Dense Retrievers Beyond Queries with LLM
Guidance", EMNLP 2025 Main Oral):

1. Expands each query into a retrieval-aligned pseudo-document using a DPO-aligned
   LLM expander (default: ``chengpingan/ExpandR_LLM``, a LoRA adapter on
   ``meta-llama/Meta-Llama-3-8B-Instruct``).
2. Encodes the original query and post-processed expansion with a dense encoder
   (default: ``chengpingan/ExpandR_Retriever``, fine-tuned from
   ``yiqingx/AnchorDR``), or reuses an existing Rankify dense retriever backend
   (such as ``contriever`` or ``bge``) in cross-retriever transfer mode.
3. Fuses the L2-normalized query and expansion embeddings
   (``query_weight * L2(q) + (1 - query_weight) * L2(d)``, default 0.5 / 0.5)
   and searches the dense index backend.

Heavy ML and indexing libraries (``torch``, ``transformers``, ``peft``,
``faiss``, ``pyserini``, ``sentencepiece``) are imported lazily inside methods
so importing this module adds no mandatory core dependencies.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import re
import unicodedata
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from rankify.dataset.dataset import Context, Document

from .base_retriever import BaseRetriever

logger = logging.getLogger(__name__)

DEFAULT_EXPANDER_MODEL = "chengpingan/ExpandR_LLM"
DEFAULT_EXPANDER_BASE_MODEL = "meta-llama/Meta-Llama-3-8B-Instruct"
LEGACY_LOCAL_LLAMA3_PATH = "Models/llama3-8b-instruct"
DEFAULT_RETRIEVER_MODEL = "chengpingan/ExpandR_Retriever"

PROMPT_TEMPLATES: dict[str, str] = {
    "q2d": "Please write a passage to answer the question.\nQuestion: {}\nPassage:",
    "q2q": "Output the rewrite of input query.\nQuery: {}\nOutput:",
    "q2e": "Write a list of keywords for the given query:\nQuery: {}\nKeywords:",
    "q2c": "Answer the following query:\n{}\nGive the rationale before answering.",
}

POST_PROCESS_PATTERNS: tuple[str, ...] = (
    "Here is a passage to answer the question:",
    "Here is a passage that answers the question:",
    "Here is a passage answering the question:",
    "Here's a passage that attempts to answer the question:",
    "Here's a passage that answers the question:",
    "Here's a passage that answers your question:",
    "Here's a possible passage:",
    "Here is a possible passage:",
    "Here is a potential passage:",
    "Here's a potential passage:",
    "Here's a passage:",
    "Here is a passage:",
    "Here is the passage:",
    "Here's the passage:",
)

_GUOKE_TRANS_TABLE = {
    ord(src): ord(dst) for src, dst in zip("‘’´“”—–-", "'''\"\"---")
}


def build_expandr_prompt(
    query: str,
    task_type: str = "q2d",
    prompt_template: str | None = None,
) -> str:
    """Build the ExpandR query-expansion prompt for a single query.

    Args:
        query: Bare input query string.
        task_type: One of ``"q2d"``, ``"q2q"``, ``"q2e"``, or ``"q2c"``.
            Ignored when ``prompt_template`` is provided.
        prompt_template: Optional custom format string containing ``{}`` or
            ``{query}`` placeholder.

    Returns:
        Formatted prompt string passed to the expander LLM.
    """
    clean_query = query.strip()
    if prompt_template is not None:
        if "{query}" in prompt_template:
            return prompt_template.format(query=clean_query)
        return prompt_template.format(clean_query)

    task_key = task_type.lower()
    if task_key not in PROMPT_TEMPLATES:
        supported = ", ".join(sorted(PROMPT_TEMPLATES))
        raise ValueError(
            f"Unsupported ExpandR task_type '{task_type}'. Supported: {supported}"
        )
    return PROMPT_TEMPLATES[task_key].format(clean_query)


def post_process_expansion(text: str | None) -> str:
    """Strip common conversational LLM preambles from a generated expansion.

    Matches the post-processing logic used in ``NEUIR/ExpandR``.

    Args:
        text: Raw generated text from the query-expansion model.

    Returns:
        Cleaned expansion text (may be empty if the model produced no content).
    """
    if not text:
        return ""
    cleaned = str(text)
    for pattern in POST_PROCESS_PATTERNS:
        if pattern in cleaned:
            cleaned = cleaned.split(pattern, 1)[1]
            break
    return cleaned.strip()


def resolve_base_model_path(
    adapter_base_model_path: str | None,
    override_base_model_path: str | None = None,
) -> str:
    """Resolve the base causal LM path when loading a LoRA expander adapter.

    The published ``chengpingan/ExpandR_LLM`` adapter config records a legacy
    local training path (``Models/llama3-8b-instruct``). When that local path
    does not exist, this falls back cleanly to
    ``meta-llama/Meta-Llama-3-8B-Instruct`` (or the caller's override).

    Args:
        adapter_base_model_path: ``base_model_name_or_path`` from ``adapter_config.json``.
        override_base_model_path: Explicit user override, if provided.

    Returns:
        Hugging Face model ID or local path for the base causal LM.
    """
    if override_base_model_path:
        return override_base_model_path
    if (
        adapter_base_model_path == LEGACY_LOCAL_LLAMA3_PATH
        and not os.path.exists(adapter_base_model_path)
    ):
        return DEFAULT_EXPANDER_BASE_MODEL
    if not adapter_base_model_path:
        return DEFAULT_EXPANDER_BASE_MODEL
    return adapter_base_model_path


def format_expanded_query_text(
    query: str,
    expansion: str | None,
    separator: str = " ",
) -> str:
    """Combine an original query and its expansion into a single text string.

    Used when ``fusion_mode="concat"``. Falls back to the bare query when the
    expansion is empty or whitespace-only.
    """
    clean_query = query.strip()
    clean_expansion = post_process_expansion(expansion)
    if not clean_expansion:
        return clean_query
    if not clean_query:
        return clean_expansion
    return f"{clean_query}{separator}{clean_expansion}"


def _l2_normalize_rows(matrix: np.ndarray) -> np.ndarray:
    """L2-normalize each row of a 2D float32 array without dividing by zero."""
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    safe_norms = np.where(norms == 0.0, 1.0, norms)
    return (arr / safe_norms).astype(np.float32)


def combine_query_and_expansion_embeddings(
    query_embeddings: np.ndarray,
    expansion_embeddings: np.ndarray | None,
    query_weight: float = 0.5,
    valid_expansion_mask: Sequence[bool] | None = None,
    normalize_inputs: bool = True,
) -> np.ndarray:
    """Fuse original query and pseudo-document embeddings per ExpandR.

    Matches ``NEUIR/ExpandR``'s ``(L2(q) + L2(d)) * 0.5`` query representation
    when ``query_weight=0.5`` and ``normalize_inputs=True``. For any query whose
    expansion is marked invalid (empty or whitespace-only), the original query
    embedding is kept untouched.

    Args:
        query_embeddings: Array of shape ``(N, D)`` for original queries.
        expansion_embeddings: Optional array of shape ``(N, D)`` for expansions.
        query_weight: Weight ``w`` in ``[0, 1]`` for the original query vector;
            the expansion receives ``1 - w``.
        valid_expansion_mask: Optional boolean sequence of length ``N``
            indicating which rows have a non-empty expansion.
        normalize_inputs: Whether to L2-normalize query and expansion rows
            before combining.

    Returns:
        Array of shape ``(N, D)`` with dtype ``float32``.
    """
    if not 0.0 <= query_weight <= 1.0:
        raise ValueError(f"query_weight must be in [0.0, 1.0], got {query_weight}")

    q_arr = np.asarray(query_embeddings, dtype=np.float32)
    if q_arr.ndim == 1:
        q_arr = q_arr.reshape(1, -1)
    if normalize_inputs:
        q_arr = _l2_normalize_rows(q_arr)

    if expansion_embeddings is None or q_arr.shape[0] == 0:
        return q_arr

    d_arr = np.asarray(expansion_embeddings, dtype=np.float32)
    if d_arr.ndim == 1:
        d_arr = d_arr.reshape(1, -1)
    if d_arr.shape != q_arr.shape:
        raise ValueError(
            f"Shape mismatch between query_embeddings {q_arr.shape} and "
            f"expansion_embeddings {d_arr.shape}"
        )
    if normalize_inputs:
        d_arr = _l2_normalize_rows(d_arr)

    fused = q_arr.copy()
    if valid_expansion_mask is None:
        mask = np.ones(q_arr.shape[0], dtype=bool)
    else:
        if len(valid_expansion_mask) != q_arr.shape[0]:
            raise ValueError(
                f"valid_expansion_mask length {len(valid_expansion_mask)} does "
                f"not match batch size {q_arr.shape[0]}"
            )
        mask = np.asarray(valid_expansion_mask, dtype=bool)

    if np.any(mask):
        fused[mask] = (
            query_weight * q_arr[mask] + (1.0 - query_weight) * d_arr[mask]
        ).astype(np.float32)
    return fused


def _is_punctuation(char: str) -> bool:
    cp = ord(char)
    if (33 <= cp <= 47) or (58 <= cp <= 64) or (91 <= cp <= 96) or (123 <= cp <= 126):
        return True
    return unicodedata.category(char).startswith("P")


def _guoke_preprocess(text: str, lower: bool = True) -> str:
    """Replicate AnchorDR's Fairseq ``GuokeTokenizer`` text normalization."""
    text = text.strip().replace("``", '"').replace("''", '"').translate(_GUOKE_TRANS_TABLE)
    tokens = text.split()

    def _split_pre(tok: str) -> tuple[str, str]:
        last_j = 0
        for idx in range(1, len(tok)):
            if not _is_punctuation(tok[idx]):
                last_j = idx
                break
        return tok[:last_j], tok[last_j:]

    def _split_post(tok: str) -> tuple[str, str]:
        last_j = len(tok)
        for idx in range(len(tok) - 2, -1, -1):
            if not _is_punctuation(tok[idx]):
                last_j = idx + 1
                break
        return tok[:last_j], tok[last_j:]

    split_tokens: list[str] = []
    for tok in tokens:
        if len(tok) > 1 and _is_punctuation(tok[0]):
            pre, rest = _split_pre(tok)
            if pre:
                split_tokens.append(pre)
            if rest:
                if _is_punctuation(rest[-1]):
                    head, tail = _split_post(rest)
                    if head:
                        split_tokens.append(head)
                    if tail:
                        split_tokens.append(tail)
                else:
                    split_tokens.append(rest)
        elif len(tok) > 1 and _is_punctuation(tok[-1]):
            head, tail = _split_post(tok)
            if head:
                split_tokens.append(head)
            if tail:
                split_tokens.append(tail)
        else:
            split_tokens.append(tok)

    line = " ".join(split_tokens)
    line = re.sub(r"' ([smdSMDtT])\b", r"'\1", line)
    line = re.sub(r"' ll\b", "'ll", line)
    line = re.sub(r"' re\b", "'re", line)
    line = re.sub(r"' ve\b", "'ve", line)
    line = re.sub(r"' LL\b", "'LL ", line)
    line = re.sub(r"' RE\b", "'RE ", line)
    line = re.sub(r"' VE\b", "'VE ", line)
    normalized = " ".join(line.split())
    return normalized.lower() if lower else normalized


class _AnchorDRFairseqTokenizer:
    """Lightweight SentencePiece + Fairseq dictionary tokenizer for AnchorDR/ExpandR_Retriever.

    ``chengpingan/ExpandR_Retriever`` (and its base checkpoint ``yiqingx/AnchorDR``)
    declares ``tokenizer_class: FairseqT5Tokenizer`` in ``tokenizer_config.json``,
    which is not shipped in upstream Hugging Face ``transformers``. This fallback
    loads ``sp.model`` and ``dict.txt`` directly using ``sentencepiece`` so the
    checkpoint runs without installing ``fairseq`` or a forked ``transformers``.
    """

    def __init__(
        self,
        sp_path: str,
        dict_path: str,
        lower: bool = True,
        n_sentinel_tokens: int = 512,
    ) -> None:
        import sentencepiece as spm

        self.lower = lower
        self.sp = spm.SentencePieceProcessor()
        self.sp.load(sp_path)

        # Fairseq dictionary reserves IDs 0..3 for <s>, <pad>, </s>, <unk>.
        self.bos_token_id = 0
        self.pad_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.vocab: dict[str, int] = {
            "<s>": 0,
            "<pad>": 1,
            "</s>": 2,
            "<unk>": 3,
        }
        with open(dict_path, "r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped or stripped.startswith("#fairseq:"):
                    continue
                symbol = stripped.rsplit(" ", 1)[0]
                if symbol not in self.vocab:
                    self.vocab[symbol] = len(self.vocab)
        for idx in range(n_sentinel_tokens):
            sentinel = f"<sen{idx:03d}>"
            if sentinel not in self.vocab:
                self.vocab[sentinel] = len(self.vocab)

    @classmethod
    def from_pretrained(cls, model_name_or_path: str) -> _AnchorDRFairseqTokenizer:
        model_dir = Path(model_name_or_path)
        if model_dir.is_dir():
            sp_path = str(model_dir / "sp.model")
            dict_path = str(model_dir / "dict.txt")
            cfg_path = model_dir / "tokenizer_config.json"
            tok_cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.is_file() else {}
        else:
            from huggingface_hub import hf_hub_download

            sp_path = hf_hub_download(model_name_or_path, filename="sp.model")
            dict_path = hf_hub_download(model_name_or_path, filename="dict.txt")
            try:
                cfg_file = hf_hub_download(model_name_or_path, filename="tokenizer_config.json")
                tok_cfg = json.loads(Path(cfg_file).read_text(encoding="utf-8"))
            except (OSError, ValueError):
                tok_cfg = {}

        return cls(
            sp_path=sp_path,
            dict_path=dict_path,
            lower=bool(tok_cfg.get("lower", True)),
            n_sentinel_tokens=int(tok_cfg.get("n_sentinel_tokens", 512)),
        )

    def _encode_single(
        self,
        text: str,
        max_length: int = 512,
        truncation: bool = True,
        add_special_tokens: bool = True,
    ) -> list[int]:
        preprocessed = _guoke_preprocess(text, lower=self.lower)
        pieces = self.sp.encode(preprocessed, out_type=str) if preprocessed else []
        token_ids = [self.vocab.get(piece, self.unk_token_id) for piece in pieces]
        if add_special_tokens:
            if truncation and max_length is not None:
                token_ids = token_ids[: max(0, max_length - 2)]
            return [self.bos_token_id] + token_ids + [self.eos_token_id]
        if truncation and max_length is not None:
            token_ids = token_ids[:max_length]
        return token_ids

    def batch_encode_plus(
        self,
        texts: Sequence[str],
        max_length: int = 512,
        padding: bool = True,
        truncation: bool = True,
        add_special_tokens: bool = True,
        return_tensors: str | None = "pt",
    ) -> dict[str, Any]:
        encoded = [
            self._encode_single(
                t,
                max_length=max_length,
                truncation=truncation,
                add_special_tokens=add_special_tokens,
            )
            for t in texts
        ]
        max_len = max((len(seq) for seq in encoded), default=0)
        input_ids: list[list[int]] = []
        attention_mask: list[list[int]] = []
        for seq in encoded:
            pad_len = (max_len - len(seq)) if padding else 0
            input_ids.append(seq + [self.pad_token_id] * pad_len)
            attention_mask.append([1] * len(seq) + [0] * pad_len)

        if return_tensors == "pt":
            import torch

            return {
                "input_ids": torch.tensor(input_ids, dtype=torch.long),
                "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            }
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    def __call__(self, texts: str | Sequence[str], **kwargs: Any) -> dict[str, Any]:
        if isinstance(texts, str):
            texts = [texts]
        return self.batch_encode_plus(texts, **kwargs)


class _NumpyDenseIndex:
    """Exact inner-product fallback matching Rankify's ``Indexer.search_knn`` API.

    Used automatically when ``faiss`` is not installed in the environment.
    """

    def __init__(self, vector_sz: int) -> None:
        self.vector_sz = vector_sz
        self.index_id_to_db_id: list[str] = []
        self._embeddings: np.ndarray | None = None

    def index_data(self, ids: Sequence[Any], embeddings: np.ndarray) -> None:
        arr = np.asarray(embeddings, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        self.index_id_to_db_id.extend(str(doc_id) for doc_id in ids)
        if self._embeddings is None:
            self._embeddings = arr
        else:
            self._embeddings = np.vstack((self._embeddings, arr))

    def search_knn(
        self,
        query_vectors: np.ndarray,
        top_docs: int,
        index_batch_size: int = 2048,
    ) -> list[tuple[list[str], np.ndarray]]:
        queries = np.asarray(query_vectors, dtype=np.float32)
        if queries.ndim == 1:
            queries = queries.reshape(1, -1)
        if queries.shape[0] == 0:
            return []
        if self._embeddings is None or self._embeddings.shape[0] == 0 or top_docs <= 0:
            return [([], np.empty((0,), dtype=np.float32)) for _ in range(queries.shape[0])]

        k = min(int(top_docs), self._embeddings.shape[0])
        results: list[tuple[list[str], np.ndarray]] = []
        batch = max(1, int(index_batch_size))
        for start in range(0, queries.shape[0], batch):
            q_chunk = queries[start : start + batch]
            scores_matrix = q_chunk @ self._embeddings.T
            for row in scores_matrix:
                if k == len(row):
                    top_idx = np.argsort(-row)
                else:
                    part = np.argpartition(-row, k - 1)[:k]
                    top_idx = part[np.argsort(-row[part])]
                valid_ids = [self.index_id_to_db_id[i] for i in top_idx]
                valid_scores = np.asarray(row[top_idx], dtype=np.float32)
                results.append((valid_ids, valid_scores))
        return results


def _iter_progress(iterable: Iterable[Any], desc: str, total: int | None = None) -> Iterable[Any]:
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=desc, total=total)
    except ImportError:
        return iterable


class ExpandRRetriever(BaseRetriever):
    """ExpandR aligned query-expansion dense retriever.

    ExpandR jointly aligns an LLM query expander with dense retriever ranking
    preferences via DPO and trains a dense retriever to consume expanded queries
    through embedding-space fusion ``query_weight * L2(q) + (1 - query_weight) * L2(d)``.

    It supports three ways to attach a dense index backend:

    1. **Corpus JSONL mode** (``corpus_path=...``): Encodes a JSONL corpus with
       ``retriever_model`` (default ``chengpingan/ExpandR_Retriever``), caches
       document embeddings under ``cache_dir``, and indexes them with Rankify's
       FAISS ``Indexer`` backend (falling back to exact NumPy search if FAISS is
       not installed).
    2. **Prebuilt Rankify dense backend reuse** (``base_retriever="contriever"``
       or ``"bge"``, or an existing dense retriever instance): Reuses Rankify's
       prebuilt dense index and encoder while applying ExpandR's DPO-aligned
       query expansions (cross-retriever transfer mode).
    3. **Existing index folder or injected backend** (``index_folder=...`` or
       explicit ``index`` + ``passage_id_map``): Loads a serialized Rankify
       dense index folder or uses a caller-provided index/encoder/expander
       directly (enabling fully offline testing or custom model integration).

    Args:
        expander_model: Hugging Face repo ID or local path for the query
            expander LLM (LoRA adapter or merged causal LM). Defaults to
            ``"chengpingan/ExpandR_LLM"``.
        retriever_model: Hugging Face repo ID or local path for the dense
            retriever checkpoint. Defaults to ``"chengpingan/ExpandR_Retriever"``.
        expander_base_model: Base causal LM used when ``expander_model`` is a
            PEFT LoRA adapter. Defaults to ``"meta-llama/Meta-Llama-3-8B-Instruct"``.
        index_type: Prebuilt index identifier (``"wiki"`` or ``"msmarco"``) when
            wrapping ``base_retriever``. Defaults to ``"wiki"``.
        index_folder: Optional path to a serialized Rankify dense index folder.
        corpus_path: Optional path to a JSONL corpus file (each line containing
            ``id``/``_id``/``docid``, ``text``/``contents``, and optional ``title``).
        base_retriever: Optional Rankify dense retriever name (``"contriever"``
            or ``"bge"``) or an already-initialized dense retriever instance to
            reuse as the index and encoding backend.
        cache_dir: Directory used to cache encoded corpus embeddings.
        device: Target device (e.g. ``"cuda"`` or ``"cpu"``). Resolved lazily if
            ``None``.
        task_type: ExpandR prompt task type (``"q2d"``, ``"q2q"``, ``"q2e"``,
            ``"q2c"``). Defaults to ``"q2d"``.
        prompt_template: Optional custom prompt format string overriding
            ``task_type``.
        max_new_tokens: Maximum number of tokens generated per query expansion.
        temperature: Sampling temperature for query expansion generation.
        top_p: Nucleus sampling ``top_p`` for query expansion generation.
        do_sample: Whether to sample during expansion generation.
        query_weight: Weight ``w`` on the original query embedding in
            ``w * L2(q) + (1 - w) * L2(d)`` (default ``0.5``).
        fusion_mode: ``"embedding"`` (canonical ExpandR embedding average) or
            ``"concat"`` (text concatenation before encoding).
        pooling: Encoder pooling strategy (``"auto"``, ``"t5_decoder"``,
            ``"t5_encoder"``, ``"mean"``, ``"cls"``). Defaults to ``"auto"``,
            which uses T5 decoder-first-token pooling for T5/AnchorDR models,
            mean pooling for Contriever, and CLS pooling otherwise.
        max_length: Maximum token length for dense encoding.
        encode_batch_size: Batch size for dense text encoding.
        normalize_embeddings: Whether to L2-normalize encoder outputs.
        id_field: Primary document ID key in JSONL corpora.
        title_field: Document title key in JSONL corpora.
        text_field: Document text key in JSONL corpora.
        expander: Optional custom expander callable ``(prompt: str) -> str | list[str]``
            or object exposing ``.generate(prompt)`` / ``.expand(query)``.
        encoder: Optional custom encoder callable ``(texts: list[str]) -> np.ndarray``
            or object exposing ``._embed_queries`` / ``._encode_queries`` / ``.encode``.
        index: Optional prebuilt dense index exposing ``search_knn(...)`` or
            FAISS ``search(...)``.
        passage_id_map: Optional mapping from document ID to passage dict
            (``{"title": ..., "text": ...}``) used alongside ``index``.
        encoder_name: Optional alias for ``retriever_model`` forwarded by
            ``Retriever(method="expandr", encoder_name=...)``.
        **kwargs: Base retriever arguments (``n_docs``, ``batch_size``, ``threads``).

    References:
        - Sijia Yao, Pengcheng Huang, Zhenghao Liu, Yu Gu, Yukun Yan, Shi Yu,
          and Ge Yu (2025). *ExpandR: Teaching Dense Retrievers Beyond Queries
          with LLM Guidance*. EMNLP 2025 (Main Oral).
          https://aclanthology.org/2025.emnlp-main.963/
    """

    def __init__(
        self,
        expander_model: str = DEFAULT_EXPANDER_MODEL,
        retriever_model: str = DEFAULT_RETRIEVER_MODEL,
        expander_base_model: str | None = DEFAULT_EXPANDER_BASE_MODEL,
        index_type: str = "wiki",
        index_folder: str | None = None,
        corpus_path: str | None = None,
        base_retriever: str | BaseRetriever | None = None,
        cache_dir: str = "./cache",
        device: str | None = None,
        task_type: str = "q2d",
        prompt_template: str | None = None,
        max_new_tokens: int = 512,
        temperature: float = 1.0,
        top_p: float = 0.9,
        do_sample: bool = True,
        query_weight: float = 0.5,
        fusion_mode: str = "embedding",
        pooling: str = "auto",
        max_length: int = 512,
        encode_batch_size: int = 32,
        normalize_embeddings: bool = True,
        id_field: str = "id",
        title_field: str = "title",
        text_field: str = "text",
        expander: Any | None = None,
        encoder: Any | None = None,
        index: Any | None = None,
        passage_id_map: dict[Any, dict[str, Any]] | None = None,
        encoder_name: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)

        if encoder_name and retriever_model == DEFAULT_RETRIEVER_MODEL:
            retriever_model = encoder_name

        if not 0.0 <= query_weight <= 1.0:
            raise ValueError(f"query_weight must be in [0.0, 1.0], got {query_weight}")
        if fusion_mode not in {"embedding", "concat"}:
            raise ValueError(
                f"Unsupported fusion_mode '{fusion_mode}'. Expected 'embedding' or 'concat'."
            )
        if pooling not in {"auto", "t5_decoder", "t5_encoder", "mean", "cls"}:
            raise ValueError(
                f"Unsupported pooling '{pooling}'. Expected one of "
                "'auto', 't5_decoder', 't5_encoder', 'mean', 'cls'."
            )
        # Validate task_type / prompt_template early.
        build_expandr_prompt("validation query", task_type=task_type, prompt_template=prompt_template)

        self.expander_model = expander_model
        self.retriever_model = retriever_model
        self.expander_base_model = expander_base_model
        self.index_type = index_type
        self.index_folder = index_folder
        self.corpus_path = corpus_path
        self.base_retriever = base_retriever
        self.cache_dir = cache_dir
        self.device = device

        self.task_type = task_type
        self.prompt_template = prompt_template
        self.max_new_tokens = max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.do_sample = do_sample
        self.query_weight = query_weight
        self.fusion_mode = fusion_mode
        self.pooling = pooling
        self.max_length = max_length
        self.encode_batch_size = encode_batch_size
        self.normalize_embeddings = normalize_embeddings

        self.id_field = id_field
        self.title_field = title_field
        self.text_field = text_field

        # Pluggable / lazily loaded components
        self._expander = expander
        self._expander_tokenizer: Any | None = None
        self._expander_hf_model: Any | None = None

        self._encoder = encoder
        self._encoder_tokenizer: Any | None = None
        self._encoder_hf_model: Any | None = None

        self.dense_retriever: Any | None = None
        self.index: Any | None = index
        self.passage_id_map: dict[Any, dict[str, Any]] = (
            dict(passage_id_map) if passage_id_map is not None else {}
        )
        self.doc_ids: list[str] = []
        self._simple_tokenizer: Any | None = None
        self._has_answers_fn: Callable[..., bool] | None = None

        self._initialize_backend()
        self.searcher = self._initialize_searcher()

    # ------------------------------------------------------------------
    # Backend & index initialization
    # ------------------------------------------------------------------

    def _resolve_device(self) -> str:
        if self.device:
            return self.device
        import torch

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        return self.device

    def _initialize_searcher(self) -> Any:
        """Return the underlying dense index object."""
        return self.index

    def _initialize_backend(self) -> None:
        if self.index is not None:
            if not self.doc_ids and self.passage_id_map:
                self.doc_ids = [str(k) for k in self.passage_id_map]
            return

        if self.base_retriever is not None:
            self._attach_base_retriever(self.base_retriever)
            return

        if self.corpus_path is not None:
            self._build_index_from_corpus(self.corpus_path)
            return

        if self.index_folder is not None:
            self._load_index_from_folder(self.index_folder)
            return

        raise ValueError(
            "ExpandRRetriever requires a dense index backend. Provide one of: "
            "`corpus_path` (JSONL corpus to encode and index with "
            f"'{self.retriever_model}'), `index_folder` (pre-built Rankify dense "
            "index directory), `index` (custom dense index object), or "
            "`base_retriever='contriever'|'bge'` to reuse Rankify's prebuilt "
            f"'{self.index_type}' dense index."
        )

    def _attach_base_retriever(self, base_retriever: str | Any) -> None:
        if isinstance(base_retriever, str):
            name = base_retriever.lower()
            device = self._resolve_device()
            if name == "contriever":
                from .contriever_retriever import ContrieverRetriever

                model_name = (
                    "facebook/contriever-msmarco"
                    if self.retriever_model == DEFAULT_RETRIEVER_MODEL
                    else self.retriever_model
                )
                self.dense_retriever = ContrieverRetriever(
                    model=model_name,
                    n_docs=self.n_docs,
                    batch_size=self.batch_size,
                    device=device,
                    index_type=self.index_type,
                    index_folder=self.index_folder,
                )
            elif name == "bge":
                from .bge_retriever import BGERetriever

                model_name = (
                    "BAAI/bge-large-en-v1.5"
                    if self.retriever_model == DEFAULT_RETRIEVER_MODEL
                    else self.retriever_model
                )
                self.dense_retriever = BGERetriever(
                    model=model_name,
                    n_docs=self.n_docs,
                    batch_size=self.batch_size,
                    device=device,
                    index_type=self.index_type,
                    index_folder=self.index_folder,
                )
            else:
                raise ValueError(
                    f"Unsupported base_retriever '{base_retriever}'. "
                    "Use 'contriever', 'bge', or pass a dense retriever instance."
                )
        else:
            self.dense_retriever = base_retriever

        if hasattr(self.dense_retriever, "index"):
            self.index = self.dense_retriever.index
        if hasattr(self.dense_retriever, "passage_id_map") and not self.passage_id_map:
            self.passage_id_map = self.dense_retriever.passage_id_map
        elif hasattr(self.dense_retriever, "doc_texts") and not self.passage_id_map:
            doc_texts = self.dense_retriever.doc_texts
            if isinstance(doc_texts, dict):
                self.passage_id_map = doc_texts
        if hasattr(self.dense_retriever, "doc_ids") and not self.doc_ids:
            self.doc_ids = list(self.dense_retriever.doc_ids)

    def _load_corpus_jsonl(self, corpus_path: str) -> tuple[list[str], list[str], list[str]]:
        if not os.path.exists(corpus_path):
            raise FileNotFoundError(f"Corpus not found: {corpus_path}")

        doc_ids: list[str] = []
        doc_texts: list[str] = []
        doc_titles: list[str] = []

        with open(corpus_path, "r", encoding="utf-8") as fh:
            for line in fh:
                if not line.strip():
                    continue
                obj = json.loads(line)
                raw_id = obj.get(
                    self.id_field,
                    obj.get("_id", obj.get("docid", len(doc_ids))),
                )
                doc_id = str(raw_id)
                text = obj.get(self.text_field, obj.get("contents", "")) or ""
                title = obj.get(self.title_field, "") or ""
                doc_ids.append(doc_id)
                doc_texts.append(text)
                doc_titles.append(title)

        return doc_ids, doc_texts, doc_titles

    def _corpus_cache_file(self, corpus_path: str) -> str | None:
        if not self.cache_dir or self._encoder is not None:
            return None
        abs_corpus = os.path.abspath(corpus_path)
        key = hashlib.sha256(f"{abs_corpus}::{self.retriever_model}".encode()).hexdigest()[:16]
        corpus_stem = Path(corpus_path).stem
        folder = os.path.join(self.cache_dir, "expandr_emb", f"{corpus_stem}_{key}")
        os.makedirs(folder, exist_ok=True)
        return os.path.join(folder, "doc_emb.npy")

    def _build_dense_index(self, doc_ids: Sequence[str], doc_embeddings: np.ndarray) -> Any:
        emb = np.asarray(doc_embeddings, dtype=np.float32)
        if emb.ndim != 2 or emb.shape[0] != len(doc_ids):
            raise ValueError(
                f"Document embeddings shape {emb.shape} does not match "
                f"{len(doc_ids)} corpus documents."
            )
        dim = emb.shape[1]
        try:
            from rankify.utils.retrievers.contriever.index import Indexer

            index = Indexer(vector_sz=dim, n_subquantizers=0, n_bits=8)
            index.index_data(list(doc_ids), emb)
            return index
        except ImportError:
            logger.info(
                "faiss is not installed; falling back to exact NumPy inner-product search."
            )
            index = _NumpyDenseIndex(vector_sz=dim)
            index.index_data(list(doc_ids), emb)
            return index

    def _build_index_from_corpus(self, corpus_path: str) -> None:
        doc_ids, doc_texts, doc_titles = self._load_corpus_jsonl(corpus_path)
        self.doc_ids = doc_ids
        self.passage_id_map = {
            doc_id: {"id": doc_id, "title": title, "text": text}
            for doc_id, text, title in zip(doc_ids, doc_texts, doc_titles)
        }
        if not doc_ids:
            self.index = _NumpyDenseIndex(vector_sz=0)
            return

        cache_file = self._corpus_cache_file(corpus_path)
        doc_emb: np.ndarray | None = None
        if cache_file and os.path.isfile(cache_file):
            cached = np.load(cache_file)
            if cached.shape[0] == len(doc_ids):
                doc_emb = cached.astype(np.float32)

        if doc_emb is None:
            combined_docs = [
                f"{title} {text}".strip() if title else text
                for title, text in zip(doc_titles, doc_texts)
            ]
            doc_emb = self.encode_texts(combined_docs, is_query=False)
            if cache_file:
                np.save(cache_file, doc_emb)

        self.index = self._build_dense_index(doc_ids, doc_emb)

    def _load_index_from_folder(self, index_folder: str) -> None:
        if not os.path.isdir(index_folder):
            raise FileNotFoundError(f"Index folder not found: {index_folder}")

        index_faiss = os.path.join(index_folder, "index.faiss")
        if os.path.isfile(index_faiss):
            from rankify.utils.retrievers.contriever.index import Indexer

            indexer = Indexer(vector_sz=768, n_subquantizers=0, n_bits=8)
            indexer.deserialize_from(index_folder)
            self.index = indexer
            self.doc_ids = [str(doc_id) for doc_id in indexer.index_id_to_db_id]
        else:
            raise FileNotFoundError(
                f"No serialized Rankify dense index ('index.faiss') found in '{index_folder}'."
            )

        if not self.passage_id_map:
            passages_tsv = os.path.join(index_folder, "passages.tsv")
            if os.path.isfile(passages_tsv):
                with open(passages_tsv, "r", encoding="utf-8") as fh:
                    header = fh.readline()
                    if header and not header.lower().startswith("id\t"):
                        parts = header.rstrip("\n").split("\t")
                        if len(parts) >= 2:
                            self.passage_id_map[parts[0]] = {
                                "id": parts[0],
                                "text": parts[1],
                                "title": parts[2] if len(parts) > 2 else "",
                            }
                    for line in fh:
                        parts = line.rstrip("\n").split("\t")
                        if len(parts) >= 2:
                            self.passage_id_map[parts[0]] = {
                                "id": parts[0],
                                "text": parts[1],
                                "title": parts[2] if len(parts) > 2 else "",
                            }
            else:
                from .index_manager import IndexManager

                loaded_corpus = IndexManager(cache_dir=self.cache_dir).load_corpus(index_folder)
                self.passage_id_map = loaded_corpus

    # ------------------------------------------------------------------
    # Lazy Hugging Face expander & encoder loading
    # ------------------------------------------------------------------

    def _ensure_expander_loaded(self) -> None:
        if self._expander is not None or self._expander_hf_model is not None:
            return

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        device = self._resolve_device()
        torch_dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        device_map = "auto" if device.startswith("cuda") else None

        is_peft_adapter = False
        adapter_cfg_file = Path(self.expander_model) / "adapter_config.json"
        if adapter_cfg_file.is_file():
            is_peft_adapter = True
        elif not Path(self.expander_model).is_dir():
            try:
                from huggingface_hub import hf_hub_download

                hf_hub_download(self.expander_model, filename="adapter_config.json")
                is_peft_adapter = True
            except (ImportError, OSError, ValueError):
                is_peft_adapter = False

        if is_peft_adapter:
            try:
                from peft import PeftConfig, PeftModel
            except ImportError as exc:
                raise ImportError(
                    f"`peft` is required to load the ExpandR LoRA adapter '{self.expander_model}'. "
                    "Install with: pip install peft  (or pass a merged Hugging Face checkpoint "
                    "via `expander_model=...`)."
                ) from exc

            peft_cfg = PeftConfig.from_pretrained(self.expander_model)
            resolved_base = resolve_base_model_path(
                peft_cfg.base_model_name_or_path,
                self.expander_base_model,
            )
            tokenizer = AutoTokenizer.from_pretrained(resolved_base)
            base_lm = AutoModelForCausalLM.from_pretrained(
                resolved_base,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )
            model = PeftModel.from_pretrained(base_lm, self.expander_model)
        else:
            tokenizer = AutoTokenizer.from_pretrained(self.expander_model)
            model = AutoModelForCausalLM.from_pretrained(
                self.expander_model,
                torch_dtype=torch_dtype,
                device_map=device_map,
            )

        if device_map is None:
            model = model.to(device)
        model.eval()
        if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
            tokenizer.pad_token = tokenizer.eos_token

        self._expander_tokenizer = tokenizer
        self._expander_hf_model = model

    def _ensure_encoder_loaded(self) -> None:
        if (
            self._encoder is not None
            or self.dense_retriever is not None
            or self._encoder_hf_model is not None
        ):
            return

        from transformers import AutoModel, AutoTokenizer

        device = self._resolve_device()
        try:
            tokenizer = AutoTokenizer.from_pretrained(self.retriever_model)
        except (ValueError, KeyError, OSError) as exc:
            if "FairseqT5Tokenizer" in str(exc) or self._is_fairseq_t5_checkpoint(
                self.retriever_model
            ):
                tokenizer = _AnchorDRFairseqTokenizer.from_pretrained(self.retriever_model)
            else:
                raise

        model = AutoModel.from_pretrained(self.retriever_model).to(device).eval()
        self._encoder_tokenizer = tokenizer
        self._encoder_hf_model = model

    @staticmethod
    def _is_fairseq_t5_checkpoint(model_name_or_path: str) -> bool:
        model_dir = Path(model_name_or_path)
        cfg_file = model_dir / "tokenizer_config.json"
        if cfg_file.is_file():
            try:
                return (
                    json.loads(cfg_file.read_text(encoding="utf-8")).get("tokenizer_class")
                    == "FairseqT5Tokenizer"
                )
            except (OSError, ValueError):
                return False
        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(model_name_or_path, filename="tokenizer_config.json")
            return (
                json.loads(Path(downloaded).read_text(encoding="utf-8")).get("tokenizer_class")
                == "FairseqT5Tokenizer"
            )
        except (ImportError, OSError, ValueError):
            return False

    # ------------------------------------------------------------------
    # Query expansion
    # ------------------------------------------------------------------

    def _format_expander_input(self, prompt: str) -> str:
        tokenizer = self._expander_tokenizer
        if tokenizer is not None and getattr(tokenizer, "chat_template", None):
            return tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}],
                add_generation_prompt=True,
                tokenize=False,
            )
        return prompt

    @staticmethod
    def _coerce_expansion_output(raw_output: Any) -> str:
        if raw_output is None:
            return ""
        if isinstance(raw_output, (list, tuple)):
            for item in raw_output:
                cleaned = post_process_expansion(item)
                if cleaned:
                    return cleaned
            return ""
        return post_process_expansion(raw_output)

    def expand_query(self, query: str) -> str:
        """Generate and post-process an ExpandR expansion for a single query."""
        return self.expand_queries([query])[0]

    def expand_queries(self, queries: Sequence[str]) -> list[str]:
        """Generate and post-process ExpandR expansions for a batch of queries."""
        if not queries:
            return []

        clean_queries = [self._preprocess_query(q) for q in queries]

        if self._expander is not None:
            expansions: list[str] = []
            for q in clean_queries:
                prompt = build_expandr_prompt(
                    q,
                    task_type=self.task_type,
                    prompt_template=self.prompt_template,
                )
                if hasattr(self._expander, "generate") and callable(self._expander.generate):
                    raw = self._expander.generate(prompt)
                elif hasattr(self._expander, "expand") and callable(self._expander.expand):
                    raw = self._expander.expand(q)
                elif callable(self._expander):
                    raw = self._expander(prompt)
                else:
                    raise TypeError(
                        "Custom `expander` must be callable or expose `.generate(prompt)` / `.expand(query)`."
                    )
                expansions.append(self._coerce_expansion_output(raw))
            return expansions

        self._ensure_expander_loaded()
        import torch

        tokenizer = self._expander_tokenizer
        model = self._expander_hf_model
        model_device = next(model.parameters()).device

        expansions = []
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": self.max_new_tokens,
            "do_sample": bool(self.do_sample and self.temperature > 0),
            "pad_token_id": tokenizer.pad_token_id,
        }
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = self.temperature
            gen_kwargs["top_p"] = self.top_p

        with torch.no_grad():
            for q in _iter_progress(clean_queries, desc="Expanding queries", total=len(clean_queries)):
                prompt = build_expandr_prompt(
                    q,
                    task_type=self.task_type,
                    prompt_template=self.prompt_template,
                )
                formatted = self._format_expander_input(prompt)
                encoded = tokenizer(formatted, return_tensors="pt").to(model_device)
                generated = model.generate(**encoded, **gen_kwargs)
                prompt_len = encoded["input_ids"].shape[1]
                decoded = tokenizer.decode(
                    generated[0][prompt_len:],
                    skip_special_tokens=True,
                )
                expansions.append(post_process_expansion(decoded))
        return expansions

    # ------------------------------------------------------------------
    # Dense encoding & query+expansion fusion
    # ------------------------------------------------------------------

    def _effective_pooling(self, model: Any) -> str:
        if self.pooling != "auto":
            return self.pooling
        model_type = getattr(getattr(model, "config", None), "model_type", "")
        if str(model_type).lower() == "t5":
            return "t5_decoder"
        if "contriever" in self.retriever_model.lower():
            return "mean"
        return "cls"

    def encode_texts(self, texts: Sequence[str], is_query: bool = True) -> np.ndarray:
        """Encode a sequence of texts into dense float32 embeddings."""
        text_list = list(texts)
        if not text_list:
            return np.empty((0, 0), dtype=np.float32)

        if self._encoder is not None:
            if hasattr(self._encoder, "_embed_queries") and callable(self._encoder._embed_queries):
                emb = self._encoder._embed_queries(text_list)
            elif hasattr(self._encoder, "_encode_queries") and callable(self._encoder._encode_queries):
                emb = self._encoder._encode_queries(text_list)
            elif hasattr(self._encoder, "encode") and callable(self._encoder.encode):
                emb = self._encoder.encode(text_list)
            elif callable(self._encoder):
                emb = self._encoder(text_list)
            else:
                raise TypeError(
                    "Custom `encoder` must be callable or expose `.encode` / `._embed_queries` / `._encode_queries`."
                )
            arr = np.asarray(emb, dtype=np.float32)
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return _l2_normalize_rows(arr) if self.normalize_embeddings else arr

        if self.dense_retriever is not None:
            if hasattr(self.dense_retriever, "_embed_queries"):
                arr = np.asarray(self.dense_retriever._embed_queries(text_list), dtype=np.float32)
            elif hasattr(self.dense_retriever, "_encode_queries"):
                arr = np.asarray(self.dense_retriever._encode_queries(text_list), dtype=np.float32)
            else:
                raise AttributeError(
                    f"Wrapped dense_retriever {type(self.dense_retriever).__name__} "
                    "does not expose `_embed_queries` or `_encode_queries`."
                )
            if arr.ndim == 1:
                arr = arr.reshape(1, -1)
            return _l2_normalize_rows(arr) if self.normalize_embeddings else arr

        self._ensure_encoder_loaded()
        import torch

        tokenizer = self._encoder_tokenizer
        model = self._encoder_hf_model
        model_device = next(model.parameters()).device
        pooling = self._effective_pooling(model)
        batch_size = max(1, int(self.encode_batch_size))

        all_embeddings: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(text_list), batch_size):
                batch = text_list[start : start + batch_size]
                if hasattr(tokenizer, "batch_encode_plus"):
                    encoded = tokenizer.batch_encode_plus(
                        batch,
                        max_length=self.max_length,
                        padding=True,
                        truncation=True,
                        add_special_tokens=True,
                        return_tensors="pt",
                    )
                else:
                    encoded = tokenizer(
                        batch,
                        max_length=self.max_length,
                        padding=True,
                        truncation=True,
                        return_tensors="pt",
                    )
                encoded = {k: v.to(model_device) for k, v in encoded.items()}

                if pooling == "t5_decoder":
                    decoder_input_ids = torch.zeros(
                        (encoded["input_ids"].shape[0], 1),
                        dtype=torch.long,
                        device=model_device,
                    )
                    outputs = model(
                        **encoded,
                        decoder_input_ids=decoder_input_ids,
                        return_dict=True,
                    )
                    reps = outputs.last_hidden_state[:, 0, :]
                elif pooling == "t5_encoder":
                    decoder_input_ids = torch.zeros(
                        (encoded["input_ids"].shape[0], 1),
                        dtype=torch.long,
                        device=model_device,
                    )
                    outputs = model(
                        **encoded,
                        decoder_input_ids=decoder_input_ids,
                        return_dict=True,
                    )
                    reps = outputs.encoder_last_hidden_state.mean(dim=1)
                elif pooling == "mean":
                    outputs = model(**encoded, return_dict=True)
                    hidden = outputs.last_hidden_state
                    mask = encoded["attention_mask"].unsqueeze(-1).type_as(hidden)
                    denom = mask.sum(dim=1).clamp(min=1e-9)
                    reps = (hidden * mask).sum(dim=1) / denom
                else:
                    outputs = model(**encoded, return_dict=True)
                    reps = outputs.last_hidden_state[:, 0, :]

                if self.normalize_embeddings:
                    reps = torch.nn.functional.normalize(reps, dim=-1)
                all_embeddings.append(reps.detach().cpu().numpy().astype(np.float32))

        return np.vstack(all_embeddings)

    def encode_expanded_queries(
        self,
        queries: Sequence[str],
        expansions: Sequence[str],
    ) -> np.ndarray:
        """Encode and combine queries with their expansions into search vectors."""
        if len(queries) != len(expansions):
            raise ValueError(
                f"Number of queries ({len(queries)}) does not match number of expansions ({len(expansions)})."
            )
        if not queries:
            return np.empty((0, 0), dtype=np.float32)

        clean_queries = [self._preprocess_query(q) for q in queries]
        clean_expansions = [post_process_expansion(exp) for exp in expansions]

        if self.fusion_mode == "concat":
            combined = [
                format_expanded_query_text(q, exp)
                for q, exp in zip(clean_queries, clean_expansions)
            ]
            return self.encode_texts(combined, is_query=True)

        query_emb = self.encode_texts(clean_queries, is_query=True)
        valid_mask = [bool(exp) for exp in clean_expansions]
        if not any(valid_mask):
            return combine_query_and_expansion_embeddings(
                query_emb,
                None,
                query_weight=self.query_weight,
                normalize_inputs=self.normalize_embeddings,
            )

        non_empty_expansions = [exp for exp, ok in zip(clean_expansions, valid_mask) if ok]
        valid_exp_emb = self.encode_texts(non_empty_expansions, is_query=False)

        full_exp_emb = np.zeros_like(query_emb, dtype=np.float32)
        valid_positions = [idx for idx, ok in enumerate(valid_mask) if ok]
        for dst_idx, src_vec in zip(valid_positions, valid_exp_emb):
            full_exp_emb[dst_idx] = src_vec

        return combine_query_and_expansion_embeddings(
            query_embeddings=query_emb,
            expansion_embeddings=full_exp_emb,
            query_weight=self.query_weight,
            valid_expansion_mask=valid_mask,
            normalize_inputs=self.normalize_embeddings,
        )

    # ------------------------------------------------------------------
    # Dense search & context construction
    # ------------------------------------------------------------------

    def _search_index(self, query_vectors: np.ndarray) -> list[tuple[list[Any], np.ndarray]]:
        if self.index is None:
            raise RuntimeError("Dense index is not initialized.")

        vectors = np.asarray(query_vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors.reshape(1, -1)
        if vectors.shape[0] == 0:
            return []

        if hasattr(self.index, "search_knn"):
            return self.index.search_knn(
                vectors,
                self.n_docs,
                index_batch_size=self.batch_size,
            )

        if hasattr(self.index, "search"):
            results: list[tuple[list[Any], np.ndarray]] = []
            batch = max(1, int(self.batch_size))
            for start in range(0, vectors.shape[0], batch):
                q_chunk = vectors[start : start + batch]
                distances, indices = self.index.search(q_chunk, self.n_docs)
                for dist_row, idx_row in zip(distances, indices):
                    valid_ids: list[Any] = []
                    valid_scores: list[float] = []
                    for score, idx in zip(dist_row, idx_row):
                        int_idx = int(idx)
                        if int_idx < 0:
                            continue
                        if self.doc_ids:
                            if int_idx >= len(self.doc_ids):
                                continue
                            valid_ids.append(self.doc_ids[int_idx])
                        else:
                            valid_ids.append(int_idx)
                        valid_scores.append(float(score))
                    results.append((valid_ids, np.asarray(valid_scores, dtype=np.float32)))
            return results

        raise AttributeError(
            f"Index object {type(self.index).__name__} must expose `search_knn` or `search`."
        )

    def _lookup_passage(self, doc_id: Any) -> dict[str, Any] | None:
        if doc_id in self.passage_id_map:
            return self.passage_id_map[doc_id]
        str_id = str(doc_id)
        if str_id in self.passage_id_map:
            return self.passage_id_map[str_id]
        try:
            int_id = int(doc_id)
            if int_id in self.passage_id_map:
                return self.passage_id_map[int_id]
        except (ValueError, TypeError):
            pass
        return None

    def _check_has_answers(self, text: str, answers: Sequence[str] | None) -> bool:
        if not answers:
            return False
        if self._has_answers_fn is None:
            try:
                from pyserini.eval.evaluate_dpr_retrieval import (
                    SimpleTokenizer,
                    has_answers,
                )

                self._simple_tokenizer = SimpleTokenizer()
                self._has_answers_fn = lambda t, ans: bool(
                    has_answers(t, list(ans), self._simple_tokenizer, regex=False)
                )
            except (ImportError, OSError, RuntimeError):
                self._has_answers_fn = lambda t, ans: any(
                    str(a).lower() in t.lower() for a in ans if str(a).strip()
                )
        return self._has_answers_fn(text, answers)

    def retrieve(self, documents: list[Document]) -> list[Document]:
        """Retrieve relevant contexts for each document using ExpandR.

        Args:
            documents: List of Rankify ``Document`` objects containing queries.

        Returns:
            The input ``Document`` objects populated with retrieved ``contexts``.
        """
        if not documents:
            return documents

        queries = [self._preprocess_query(doc.question.question) for doc in documents]
        expansions = self.expand_queries(queries)
        query_embeddings = self.encode_expanded_queries(queries, expansions)
        search_results = self._search_index(query_embeddings)

        for document, (doc_ids, scores) in zip(documents, search_results):
            contexts: list[Context] = []
            answers = document.answers.answers if document.answers else []
            for doc_id, score in zip(doc_ids, scores):
                passage = self._lookup_passage(doc_id)
                if passage is None:
                    continue
                text = passage.get("text", passage.get("contents", "")) or ""
                title = passage.get("title", "") or ""
                contexts.append(
                    Context(
                        id=doc_id,
                        title=title,
                        text=text,
                        score=float(score),
                        has_answer=self._check_has_answers(text, answers),
                    )
                )
            document.contexts = contexts

        return documents
