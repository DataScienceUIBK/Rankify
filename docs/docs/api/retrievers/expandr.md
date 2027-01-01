# ExpandR Retriever

`ExpandRRetriever` integrates [ExpandR: Teaching Dense Retrievers Beyond Queries with LLM Guidance](https://aclanthology.org/2025.emnlp-main.963/) (EMNLP 2025 Main Oral; [arXiv:2502.17057](https://arxiv.org/abs/2502.17057); reference code: [`NEUIR/ExpandR`](https://github.com/NEUIR/ExpandR)).

ExpandR aligns an open-weight LLM query expander with dense retriever ranking preferences via DPO, encodes the original query and the generated pseudo-document, and averages their L2-normalized embeddings (`query_weight * L2(q) + (1 - query_weight) * L2(d)`, default `0.5 / 0.5`) before searching Rankify's dense index backend.

## Quickstart

### 1. Paired ExpandR Checkpoints on a Custom / BEIR JSONL Corpus

```python
from rankify.dataset.dataset import Answer, Document, Question
from rankify.retrievers.retriever import Retriever

documents = [
    Document(
        question=Question("Why do coastal cities experience milder winters than inland cities?"),
        answers=Answer(["high specific heat capacity"]),
    )
]

# Uses chengpingan/ExpandR_LLM (LoRA on Meta-Llama-3-8B-Instruct)
# and chengpingan/ExpandR_Retriever (AnchorDR T5 dense encoder).
retriever = Retriever(
    method="expandr",
    n_docs=10,
    corpus_path="data/beir/scifact/corpus.jsonl",
    expander_model="chengpingan/ExpandR_LLM",
    expander_base_model="meta-llama/Meta-Llama-3-8B-Instruct",
    retriever_model="chengpingan/ExpandR_Retriever",
)

retrieved_documents = retriever.retrieve(documents)
for ctx in retrieved_documents[0].contexts[:3]:
    print(ctx.id, ctx.score, ctx.title)
```

### 2. Reusing an Existing Prebuilt Rankify Dense Index (Cross-Retriever Transfer)

```python
from rankify.dataset.dataset import Answer, Document, Question
from rankify.retrievers.retriever import Retriever

documents = [
    Document(
        question=Question("Who discovered penicillin?"),
        answers=Answer(["Alexander Fleming"]),
    )
]

# Reuses Rankify's prebuilt BGE or Contriever FAISS dense index
# with ExpandR's DPO-aligned query expansions.
retriever = Retriever(
    method="expandr",
    n_docs=10,
    index_type="wiki",
    base_retriever="bge",  # or "contriever"
    expander_model="chengpingan/ExpandR_LLM",
)

retrieved_documents = retriever.retrieve(documents)
```

## Optional Dependencies

`ExpandRRetriever` adds no mandatory core dependencies to Rankify. Heavy libraries are imported lazily inside the retriever only when needed:

- **Default LoRA expander (`chengpingan/ExpandR_LLM`)**: requires `torch`, `transformers`, and `peft` (already included in `rankify[reranking]`), plus access to `meta-llama/Meta-Llama-3-8B-Instruct`. Passing a locally merged causal LM via `expander_model="/path/to/merged_expandr_llm"` removes the `peft` requirement.
- **Default dense retriever (`chengpingan/ExpandR_Retriever`)**: requires `torch`, `transformers`, and `sentencepiece` (in core dependencies).
- **Dense indexing**: uses Rankify's FAISS `Indexer` when `faiss` (`rankify[retriever]`) is installed, with an exact NumPy inner-product fallback otherwise.

## Checkpoints & Licenses

| Component | Artifact | Base Weights | Verified License Metadata |
| --- | --- | --- | --- |
| Reference implementation | [`NEUIR/ExpandR`](https://github.com/NEUIR/ExpandR) | — | **MIT License** (vendored `src/transformers/` in upstream repo retains Apache-2.0; not vendored in Rankify) |
| Query expander (default) | [`chengpingan/ExpandR_LLM`](https://huggingface.co/chengpingan/ExpandR_LLM) (PEFT LoRA adapter) | [`meta-llama/Meta-Llama-3-8B-Instruct`](https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct) | Adapter Hugging Face card does not declare an explicit `license` field; base weights are governed by the **Meta Llama 3 Community License Agreement** (`license: llama3`, gated on Hugging Face) |
| Dense retriever (default) | [`chengpingan/ExpandR_Retriever`](https://huggingface.co/chengpingan/ExpandR_Retriever) (T5 dense encoder) | [`yiqingx/AnchorDR`](https://huggingface.co/yiqingx/AnchorDR) | Neither the `chengpingan/ExpandR_Retriever` nor `yiqingx/AnchorDR` Hugging Face model card (nor upstream `yiqingxyq/AnchorDR`) declares an explicit SPDX `license` field; check with the upstream authors before commercial redistribution |
| Optional transfer backend | [`BAAI/bge-large-en-v1.5`](https://huggingface.co/BAAI/bge-large-en-v1.5) (`base_retriever="bge"`) | — | **MIT License** (`license: mit` on Hugging Face) |

## API Reference

::: rankify.retrievers.expandr_retriever
    options:
        show_source: true
        members: true
        show_root_heading: true
        heading_level: 2
        docstring_style: google
