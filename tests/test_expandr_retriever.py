"""Offline unit tests for ExpandRRetriever (no model downloads, no GPU)."""

import importlib.util
import json
import sys
import types
from pathlib import Path

import numpy as np
import pytest

from rankify.dataset.dataset import Answer, Document, Question

ROOT = Path(__file__).resolve().parents[1]


def _load_module(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def expandr_module():
    """Load expandr_retriever.py directly with heavy optional libs blocked."""
    heavy_libs = [
        "torch",
        "transformers",
        "peft",
        "faiss",
        "pyserini",
        "pyserini.eval",
        "pyserini.eval.evaluate_dpr_retrieval",
        "sentencepiece",
    ]
    pkg_names = [
        "rankify.retrievers",
        "rankify.retrievers.base_retriever",
        "rankify.retrievers.expandr_retriever",
    ]
    saved = {n: sys.modules.get(n) for n in heavy_libs + pkg_names}
    try:
        for lib in heavy_libs:
            sys.modules[lib] = None  # Block accidental top-level heavy imports

        pkg = types.ModuleType("rankify.retrievers")
        pkg.__path__ = [str(ROOT / "rankify/retrievers")]
        sys.modules["rankify.retrievers"] = pkg

        _load_module("rankify.retrievers.base_retriever", "rankify/retrievers/base_retriever.py")
        yield _load_module(
            "rankify.retrievers.expandr_retriever",
            "rankify/retrievers/expandr_retriever.py",
        )
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


@pytest.fixture
def retriever_factory_module(expandr_module):
    """Load rankify/retrievers/retriever.py with optional sibling retrievers stubbed."""
    sibling_modules = {
        "rankify.retrievers.bm25_retriever": ("BM25Retriever",),
        "rankify.retrievers.dense_retriever": ("DenseRetriever",),
        "rankify.retrievers.ance_retriever": ("ANCERetriever",),
        "rankify.retrievers.bge_retriever": ("BGERetriever",),
        "rankify.retrievers.colbert_retriever": ("ColBERTRetriever",),
        "rankify.retrievers.contriever_retriever": ("ContrieverRetriever",),
        "rankify.retrievers.online_retriever": ("OnlineRetriever",),
        "rankify.retrievers.hyde_retriever": ("HydeRetriever",),
        "rankify.retrievers.diver_dense_retriever": ("DiverDenseRetriever",),
        "rankify.retrievers.diver_bm25_retriever": ("DiverBM25Retriever",),
        "rankify.retrievers.reasonir_retriever": ("ReasonIRRetriever",),
        "rankify.retrievers.reasonembed_retriever": ("ReasonEmbedRetriever",),
        "rankify.retrievers.bge_reasoner_retriever": ("BgeReasonerRetriever",),
        "rankify.retrievers.unicoil_retriever": ("UniCOILRetriever",),
        "rankify.retrievers.splade_v2_retriever": ("SpladeV2Retriever",),
        "rankify.retrievers.api_embedding_retriever": ("APIEmbeddingRetriever",),
    }
    names = list(sibling_modules) + ["rankify.retrievers.retriever"]
    saved = {n: sys.modules.get(n) for n in names}
    try:
        for mod_name, cls_names in sibling_modules.items():
            stub = types.ModuleType(mod_name)
            for cls_name in cls_names:
                setattr(stub, cls_name, type(cls_name, (), {}))
            sys.modules[mod_name] = stub

        yield _load_module("rankify.retrievers.retriever", "rankify/retrievers/retriever.py")
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old


class StubExpander:
    def __init__(self, mapping):
        self.mapping = mapping
        self.prompts = []

    def generate(self, prompt: str):
        self.prompts.append(prompt)
        for key, value in self.mapping.items():
            if key in prompt:
                return value
        return ""


class StubEncoder:
    """Deterministic keyword-to-vector encoder for offline tests."""

    def __init__(self):
        self.calls = []
        self.encoded_texts = []

    def __call__(self, texts):
        self.calls.append(list(texts))
        self.encoded_texts.extend(texts)
        rows = []
        for text in texts:
            lower = text.lower()
            vec = np.array(
                [
                    1.0 if ("coastal" in lower or "ocean" in lower or "maritime" in lower) else 0.0,
                    1.0 if ("heat capacity" in lower or "thermal" in lower or "mild" in lower) else 0.0,
                    1.0 if ("desert" in lower or "arid" in lower) else 0.0,
                    1.0 if ("rail" in lower or "transit" in lower) else 0.0,
                ],
                dtype=np.float32,
            )
            if np.all(vec == 0.0):
                vec = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
            rows.append(vec)
        return np.stack(rows, axis=0)


class StubKnnIndex:
    def __init__(self, doc_ids, doc_vectors):
        self.doc_ids = list(doc_ids)
        self.doc_vectors = np.asarray(doc_vectors, dtype=np.float32)
        self.received_vectors = []
        self.received_top_k = []
        self.received_batch_sizes = []

    def search_knn(self, query_vectors, top_docs, index_batch_size=None):
        q = np.asarray(query_vectors, dtype=np.float32)
        self.received_vectors.append(q.copy())
        self.received_top_k.append(top_docs)
        self.received_batch_sizes.append(index_batch_size)
        scores = q @ self.doc_vectors.T
        out = []
        for row in scores:
            order = np.argsort(-row)[:top_docs]
            out.append(([self.doc_ids[i] for i in order], row[order].astype(np.float32)))
        return out


def _sample_passages():
    return {
        "doc_ocean": {
            "id": "doc_ocean",
            "title": "Maritime Climate Moderation",
            "text": "Ocean water has a high specific heat capacity that keeps coastal winters mild.",
        },
        "doc_desert": {
            "id": "doc_desert",
            "title": "Arid Basin Cycles",
            "text": "Dry deserts cool rapidly at night.",
        },
        "doc_urban": {
            "id": "doc_urban",
            "title": "Urban Transit",
            "text": "Electric rail connects suburbs to downtown.",
        },
    }


def _sample_doc_vectors():
    # L2-normalized document vectors aligned with StubEncoder dimensions.
    ocean = np.array([1.0, 1.0, 0.0, 0.0], dtype=np.float32)
    ocean /= np.linalg.norm(ocean)
    desert = np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    urban = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    return np.stack([ocean, desert, urban], axis=0)


def test_optional_lazy_import_without_heavy_dependencies(expandr_module):
    """Module imports and stubbed retrieval work with torch/transformers/faiss/pyserini absent."""
    assert sys.modules["torch"] is None
    assert sys.modules["transformers"] is None
    assert sys.modules["peft"] is None
    assert sys.modules["faiss"] is None
    assert sys.modules["pyserini"] is None

    expander = StubExpander(
        {
            "coastal cities": (
                "Here is a passage to answer the question: "
                "Ocean water has a high specific heat capacity and moderates thermal swings."
            )
        }
    )
    encoder = StubEncoder()
    index = StubKnnIndex(["doc_ocean", "doc_desert", "doc_urban"], _sample_doc_vectors())

    retriever = expandr_module.ExpandRRetriever(
        n_docs=2,
        batch_size=4,
        expander=expander,
        encoder=encoder,
        index=index,
        passage_id_map=_sample_passages(),
    )
    docs = [
        Document(
            Question("Why do coastal cities have mild winters?"),
            Answer(["specific heat capacity"]),
        )
    ]

    result = retriever.retrieve(docs)
    assert len(result) == 1
    assert [ctx.id for ctx in result[0].contexts] == ["doc_ocean", "doc_desert"]
    assert result[0].contexts[0].has_answer is True
    assert result[0].contexts[1].has_answer is False


def test_registration_via_unified_retriever_factory(expandr_module, retriever_factory_module):
    """Retriever(method='expandr', ...) dispatches to ExpandRRetriever cleanly."""
    assert retriever_factory_module.METHOD_MAP["expandr"] is expandr_module.ExpandRRetriever
    assert "expandr" in retriever_factory_module.Retriever.supported_methods()

    expander = StubExpander({"coastal": "Ocean thermal inertia produces mild winters."})
    encoder = StubEncoder()
    index = StubKnnIndex(["doc_ocean", "doc_desert", "doc_urban"], _sample_doc_vectors())

    unified = retriever_factory_module.Retriever(
        method="expandr",
        n_docs=2,
        encoder_name="custom/expandr-encoder",
        expander=expander,
        encoder=encoder,
        index=index,
        passage_id_map=_sample_passages(),
    )

    assert isinstance(unified.retriever, expandr_module.ExpandRRetriever)
    assert unified.retriever.retriever_model == "custom/expandr-encoder"
    assert unified.retriever.n_docs == 2

    docs = [Document(Question("Why are coastal winters mild?"), Answer(["heat capacity"]))]
    unified.retrieve(docs)
    assert docs[0].contexts[0].id == "doc_ocean"


def test_prompt_templates_post_processing_and_base_model_resolution(expandr_module):
    q2d = expandr_module.build_expandr_prompt("What is photosynthesis?")
    assert q2d == (
        "Please write a passage to answer the question.\n"
        "Question: What is photosynthesis?\n"
        "Passage:"
    )

    assert "Keywords:" in expandr_module.build_expandr_prompt("solar cells", task_type="q2e")
    assert "Output:" in expandr_module.build_expandr_prompt("solar cells", task_type="q2q")
    assert "rationale" in expandr_module.build_expandr_prompt("solar cells", task_type="q2c")

    custom = expandr_module.build_expandr_prompt(
        "DNA repair", prompt_template="Expand query: {query}"
    )
    assert custom == "Expand query: DNA repair"

    with pytest.raises(ValueError, match="Unsupported ExpandR task_type"):
        expandr_module.build_expandr_prompt("test", task_type="unknown")

    assert (
        expandr_module.post_process_expansion(
            "Here's a passage that answers the question:  Mitochondria produce ATP.  "
        )
        == "Mitochondria produce ATP."
    )
    assert expandr_module.post_process_expansion("   \n  ") == ""
    assert expandr_module.post_process_expansion(None) == ""

    assert (
        expandr_module.resolve_base_model_path("Models/llama3-8b-instruct")
        == expandr_module.DEFAULT_EXPANDER_BASE_MODEL
    )
    assert (
        expandr_module.resolve_base_model_path("Models/llama3-8b-instruct", "custom/llama3")
        == "custom/llama3"
    )
    assert expandr_module.resolve_base_model_path("org/custom-base") == "org/custom-base"


def test_embeds_bare_query_not_prompt_and_computes_exact_fusion(expandr_module):
    """Mirror test_hyde_query_embedding.py: encode bare query + expansion, never the prompt."""
    expander = StubExpander(
        {
            "coastal": "Here is a passage: High thermal heat capacity moderates temperature.",
        }
    )
    encoder = StubEncoder()
    index = StubKnnIndex(["doc_ocean", "doc_desert", "doc_urban"], _sample_doc_vectors())

    retriever = expandr_module.ExpandRRetriever(
        n_docs=3,
        batch_size=2,
        query_weight=0.5,
        expander=expander,
        encoder=encoder,
        index=index,
        passage_id_map=_sample_passages(),
    )

    docs = [Document(Question("coastal climate?"), Answer(["heat capacity"]))]
    retriever.retrieve(docs)

    # Prompt was passed to the expander, NOT to the dense encoder.
    assert len(expander.prompts) == 1
    assert "Please write a passage to answer the question." in expander.prompts[0]
    assert encoder.encoded_texts[0] == "coastal climate?"
    assert encoder.encoded_texts[1] == "High thermal heat capacity moderates temperature."
    assert not any("Please write a passage" in t for t in encoder.encoded_texts)

    # Exact ExpandR embedding fusion: 0.5 * L2(q) + 0.5 * L2(d).
    q_vec = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)  # "coastal climate?"
    d_vec = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)  # "High thermal heat capacity..."
    expected = 0.5 * q_vec + 0.5 * d_vec
    np.testing.assert_allclose(index.received_vectors[0][0], expected, atol=1e-6)
    assert index.received_top_k == [3]
    assert index.received_batch_sizes == [2]


def test_empty_and_whitespace_expansion_fallback_preserves_query_vector(expandr_module):
    """When expansion is empty or only a preamble, fall back cleanly to L2(query)."""
    expander = StubExpander(
        {
            "coastal": "   ",
            "desert": ["Here's a passage:   "],
            "rail": "High thermal heat capacity",
        }
    )
    encoder = StubEncoder()
    index = StubKnnIndex(["doc_ocean", "doc_desert", "doc_urban"], _sample_doc_vectors())

    retriever = expandr_module.ExpandRRetriever(
        n_docs=2,
        expander=expander,
        encoder=encoder,
        index=index,
        passage_id_map=_sample_passages(),
    )

    docs = [
        Document(Question("coastal?"), Answer(["ocean"])),
        Document(Question("desert?"), Answer(["desert"])),
        Document(Question("rail?"), Answer(["rail"])),
    ]
    retriever.retrieve(docs)

    # First call encoded all 3 bare queries; second call encoded ONLY the 1 non-empty expansion.
    assert len(encoder.calls) == 2
    assert encoder.calls[0] == ["coastal?", "desert?", "rail?"]
    assert encoder.calls[1] == ["High thermal heat capacity"]

    fused = index.received_vectors[0]
    np.testing.assert_allclose(fused[0], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(fused[1], [0.0, 0.0, 1.0, 0.0], atol=1e-6)
    np.testing.assert_allclose(fused[2], [0.0, 0.5, 0.0, 0.5], atol=1e-6)


def test_concat_fusion_mode_and_custom_prompt_and_generation_params(expandr_module):
    received_prompts = []

    def callable_expander(prompt: str) -> str:
        received_prompts.append(prompt)
        return "Here's a passage: thermal heat capacity"

    encoder = StubEncoder()
    index = StubKnnIndex(["doc_ocean", "doc_desert", "doc_urban"], _sample_doc_vectors())

    retriever = expandr_module.ExpandRRetriever(
        n_docs=1,
        fusion_mode="concat",
        prompt_template="Rewrite for dense search: {}",
        max_new_tokens=128,
        temperature=0.7,
        top_p=0.95,
        expander=callable_expander,
        encoder=encoder,
        index=index,
        passage_id_map=_sample_passages(),
    )

    assert retriever.max_new_tokens == 128
    assert retriever.temperature == 0.7
    assert retriever.top_p == 0.95

    docs = [Document(Question("coastal?"), Answer(["heat capacity"]))]
    retriever.retrieve(docs)

    assert received_prompts == ["Rewrite for dense search: coastal?"]
    assert encoder.encoded_texts == ["coastal? thermal heat capacity"]
    assert docs[0].contexts[0].id == "doc_ocean"


def test_reuses_wrapped_base_retriever_and_filters_faiss_sentinels(expandr_module):
    """Wraps a BGE-like dense retriever exposing raw FAISS search() and skips -1 sentinels."""

    class FakeRawFaissIndex:
        def search(self, query_vectors, top_k):
            n = query_vectors.shape[0]
            distances = np.array([[0.95, 0.40, -3.4e38, 0.10]] * n, dtype=np.float32)
            indices = np.array([[0, 99, -1, 1]] * n, dtype=np.int64)
            return distances, indices

    class FakeDenseRetriever:
        def __init__(self):
            self.index = FakeRawFaissIndex()
            self.doc_ids = ["doc_ocean", "doc_desert"]
            self.doc_texts = {
                "doc_ocean": {"title": "Ocean", "text": "Ocean thermal inertia"},
                "doc_desert": {"title": "Desert", "text": "Arid desert"},
            }
            self.embedded = []

        def _encode_queries(self, texts):
            self.embedded.extend(texts)
            return StubEncoder()(texts)

    fake_base = FakeDenseRetriever()
    retriever = expandr_module.ExpandRRetriever(
        n_docs=4,
        base_retriever=fake_base,
        expander=lambda _prompt: "thermal inertia",
    )

    docs = [Document(Question("coastal?"), Answer(["thermal"]))]
    retriever.retrieve(docs)

    assert fake_base.embedded == ["coastal?", "thermal inertia"]
    assert [c.id for c in docs[0].contexts] == ["doc_ocean", "doc_desert"]
    assert [c.score for c in docs[0].contexts] == pytest.approx([0.95, 0.10])
    assert docs[0].contexts[0].has_answer is True


def test_corpus_jsonl_end_to_end_batching_and_duplicate_document_ids(expandr_module, tmp_path):
    """Builds dense index from BEIR-style corpus JSONL and preserves per-document results."""
    corpus_file = tmp_path / "corpus.jsonl"
    rows = [
        {
            "_id": "beir_ocean",
            "title": "Maritime Climate",
            "text": "Ocean water has a high specific heat capacity.",
        },
        {
            "_id": "beir_desert",
            "title": "Desert Weather",
            "text": "Arid desert nights cool down fast.",
        },
        {
            "_id": "beir_rail",
            "title": "Urban Rail",
            "text": "Electric transit trains run daily.",
        },
    ]
    corpus_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    expander = StubExpander(
        {
            "coastal": "Ocean water specific heat capacity.",
            "desert": "Dry arid climate.",
            "train": "Urban rail transit.",
        }
    )
    encoder = StubEncoder()

    retriever = expandr_module.ExpandRRetriever(
        n_docs=2,
        batch_size=2,
        corpus_path=str(corpus_file),
        cache_dir=str(tmp_path / "cache"),
        expander=expander,
        encoder=encoder,
    )

    # Duplicate/None IDs must never overwrite each other's contexts.
    docs = [
        Document(Question("Why are coastal winters mild?"), Answer(["heat capacity"])),
        Document(Question("Why is a desert cold at night?"), Answer(["desert"]), id="dup"),
        Document(Question("How do city trains operate?"), Answer(["trains"]), id="dup"),
    ]
    results = retriever.retrieve(docs)

    assert [d.contexts[0].id for d in results] == ["beir_ocean", "beir_desert", "beir_rail"]
    assert [d.contexts[0].has_answer for d in results] == [True, True, True]
    assert retriever.retrieve([]) == []


def test_validation_and_guoke_preprocessing(expandr_module):
    with pytest.raises(ValueError, match="requires a dense index backend"):
        expandr_module.ExpandRRetriever()

    with pytest.raises(ValueError, match="query_weight"):
        expandr_module.ExpandRRetriever(
            query_weight=1.5,
            index=StubKnnIndex(["d1"], [[1.0, 0.0]]),
        )

    with pytest.raises(ValueError, match="Unsupported fusion_mode"):
        expandr_module.ExpandRRetriever(
            fusion_mode="invalid",
            index=StubKnnIndex(["d1"], [[1.0, 0.0]]),
        )

    with pytest.raises(ValueError, match="Unsupported pooling"):
        expandr_module.ExpandRRetriever(
            pooling="invalid",
            index=StubKnnIndex(["d1"], [[1.0, 0.0]]),
        )

    retriever = expandr_module.ExpandRRetriever(
        query_weight=0.75,
        expander=lambda _p: "thermal",
        encoder=StubEncoder(),
        index=StubKnnIndex(["d1"], [[1.0, 0.0, 0.0, 0.0]]),
        passage_id_map={"d1": {"title": "T", "text": "X"}},
    )
    weighted = retriever.encode_expanded_queries(["coastal"], ["thermal"])
    np.testing.assert_allclose(weighted[0], [0.75, 0.25, 0.0, 0.0], atol=1e-6)

    with pytest.raises(ValueError, match="does not match"):
        retriever.encode_expanded_queries(["q1", "q2"], ["e1"])

    assert expandr_module._guoke_preprocess("It's warm, right?", lower=True) == "it's warm , right ?"
    assert expandr_module._guoke_preprocess("“Hello,” they said.", lower=True) == '" hello ," they said .'
    assert expandr_module._guoke_preprocess("Don't stop! “Coastal” cities—mild?", lower=True) == (
        'don\'t stop ! " coastal " cities-mild ?'
    )


def test_zero_vector_safe_normalization_and_empty_corpus(expandr_module, tmp_path):
    zero_q = np.array([[0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    exp_v = np.array([[3.0, 4.0, 0.0, 0.0]], dtype=np.float32)
    fused = expandr_module.combine_query_and_expansion_embeddings(zero_q, exp_v, query_weight=0.5)
    assert np.all(np.isfinite(fused))
    np.testing.assert_allclose(fused[0], [0.3, 0.4, 0.0, 0.0], atol=1e-6)

    empty_corpus = tmp_path / "empty.jsonl"
    empty_corpus.write_text("\n", encoding="utf-8")
    retriever = expandr_module.ExpandRRetriever(
        n_docs=3,
        corpus_path=str(empty_corpus),
        expander=lambda _p: "expansion",
        encoder=StubEncoder(),
    )
    docs = [Document(Question("coastal?"), Answer(["ocean"]))]
    retriever.retrieve(docs)
    assert docs[0].contexts == []


def test_hf_encoder_t5_decoder_and_masked_mean_pooling_offline():
    """Verify T5 decoder_input_ids and masked mean pooling offline when torch is installed."""
    torch = pytest.importorskip("torch")

    saved = {
        n: sys.modules.get(n)
        for n in [
            "rankify.retrievers",
            "rankify.retrievers.base_retriever",
            "rankify.retrievers.expandr_retriever",
        ]
    }
    try:
        pkg = types.ModuleType("rankify.retrievers")
        pkg.__path__ = [str(ROOT / "rankify/retrievers")]
        sys.modules["rankify.retrievers"] = pkg
        _load_module("rankify.retrievers.base_retriever", "rankify/retrievers/base_retriever.py")
        expandr_mod = _load_module(
            "rankify.retrievers.expandr_retriever",
            "rankify/retrievers/expandr_retriever.py",
        )

        class _DummyOutput:
            def __init__(self, last_hidden_state):
                self.last_hidden_state = last_hidden_state

        class _DummyTokenizer:
            def batch_encode_plus(self, batch, **_kwargs):
                if len(batch) == 1:
                    return {
                        "input_ids": torch.tensor([[1, 2]], dtype=torch.long),
                        "attention_mask": torch.tensor([[1, 1]], dtype=torch.long),
                    }
                return {
                    "input_ids": torch.tensor([[1, 2, 0], [3, 4, 5]], dtype=torch.long),
                    "attention_mask": torch.tensor([[1, 1, 0], [1, 1, 1]], dtype=torch.long),
                }

        class _DummyT5(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(model_type="t5")
                self.p = torch.nn.Parameter(torch.zeros(1))
                self.seen_decoder_ids = []

            def forward(
                self, input_ids, attention_mask=None, decoder_input_ids=None, return_dict=True
            ):
                assert decoder_input_ids is not None
                self.seen_decoder_ids.append(decoder_input_ids.clone())
                bsz = input_ids.shape[0]
                hidden = torch.tensor([[3.0, 4.0]], dtype=torch.float32).repeat(bsz, 1, 1)
                return _DummyOutput(hidden)

        class _DummyBert(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = types.SimpleNamespace(model_type="bert")
                self.p = torch.nn.Parameter(torch.zeros(1))

            def forward(self, input_ids, attention_mask=None, return_dict=True):
                bsz, seq = input_ids.shape
                hidden = torch.zeros((bsz, seq, 2), dtype=torch.float32)
                for i in range(bsz):
                    for j in range(seq):
                        tok = int(input_ids[i, j])
                        hidden[i, j] = torch.tensor([100.0, 0.0] if tok == 0 else [0.0, float(tok)])
                return _DummyOutput(hidden)

        retriever = expandr_mod.ExpandRRetriever(
            pooling="auto",
            expander=lambda _p: "",
            index=StubKnnIndex(["d1"], [[1.0, 0.0]]),
            passage_id_map={"d1": {"title": "T", "text": "X"}},
        )
        t5 = _DummyT5().eval()
        retriever._encoder_hf_model = t5
        retriever._encoder_tokenizer = _DummyTokenizer()
        t5_emb = retriever.encode_texts(["a", "b"])
        assert len(t5.seen_decoder_ids) == 1
        assert t5.seen_decoder_ids[0].shape == (2, 1)
        assert torch.all(t5.seen_decoder_ids[0] == 0)
        np.testing.assert_allclose(t5_emb[0], [0.6, 0.8], atol=1e-6)

        retriever.pooling = "mean"
        retriever._encoder_hf_model = _DummyBert().eval()
        alone = retriever.encode_texts(["a"])
        batched = retriever.encode_texts(["a", "b"])
        np.testing.assert_allclose(batched[0], alone[0], atol=1e-6)
        np.testing.assert_allclose(batched[0], [0.0, 1.0], atol=1e-6)
    finally:
        for name, old in saved.items():
            if old is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = old

