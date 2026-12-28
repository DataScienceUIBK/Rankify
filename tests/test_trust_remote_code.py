"""Model wrappers and ColBERT class_factory must default trust_remote_code to False.

The exception is Rankify's built-in models that cannot load without their own code
(``rankify.utils.remote_code``); an explicit choice always wins.
"""

import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
import torch

from rankify.models.llm_layerwise_ranker import LLMLayerWiseRanker
from rankify.models.prp_reranker import PRPReranker
from rankify.models.rankgpt import RankGPT
from rankify.models.sentence_transformer_reranker import SentenceTransformerReranker
from rankify.models.tart_reranker import TARTReranker
from rankify.models.transformer_ranker import TransformerRanker

ROOT = Path(__file__).resolve().parents[1]


def _fake_model():
    model = MagicMock()
    model.to.return_value = model
    model.eval.return_value = model
    return model


def _load_module(name: str, relpath: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / relpath)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def load_retriever_module():
    """Load retriever modules without optional pyserini/torchmetrics dependencies."""
    retriever_mods = [
        "reasonir_retriever",
        "diver_dense_retriever",
        "reasonembed_retriever",
        "bge_reasoner_retriever",
    ]
    stub_names = [
        "pyserini",
        "pyserini.eval",
        "pyserini.eval.evaluate_dpr_retrieval",
        "torchmetrics",
        "torchmetrics.functional",
        "torchmetrics.functional.pairwise",
        "rankify.retrievers",
        "rankify.retrievers.base_retriever",
        *(f"rankify.retrievers.{m}" for m in retriever_mods),
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}

    try:
        pyserini_mod = types.ModuleType("pyserini")
        eval_mod = types.ModuleType("pyserini.eval")
        dpr_eval_mod = types.ModuleType("pyserini.eval.evaluate_dpr_retrieval")
        dpr_eval_mod.has_answers = lambda *a, **kw: False
        dpr_eval_mod.SimpleTokenizer = MagicMock
        pyserini_mod.eval = eval_mod
        sys.modules["pyserini"] = pyserini_mod
        sys.modules["pyserini.eval"] = eval_mod
        sys.modules["pyserini.eval.evaluate_dpr_retrieval"] = dpr_eval_mod

        tm_mod = types.ModuleType("torchmetrics")
        tm_func = types.ModuleType("torchmetrics.functional")
        tm_pair = types.ModuleType("torchmetrics.functional.pairwise")
        tm_pair.pairwise_cosine_similarity = lambda a, b: a @ b.T
        sys.modules["torchmetrics"] = tm_mod
        sys.modules["torchmetrics.functional"] = tm_func
        sys.modules["torchmetrics.functional.pairwise"] = tm_pair

        pkg = types.ModuleType("rankify.retrievers")
        pkg.__path__ = [str(ROOT / "rankify" / "retrievers")]
        sys.modules["rankify.retrievers"] = pkg
        _load_module("rankify.retrievers.base_retriever", "rankify/retrievers/base_retriever.py")

        def _loader(mod_name: str):
            return _load_module(
                f"rankify.retrievers.{mod_name}",
                f"rankify/retrievers/{mod_name}.py",
            )

        yield _loader
    finally:
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


@pytest.mark.parametrize("opt_in", [False, True])
def test_transformer_ranker_trust_remote_code(opt_in):
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch(
            "rankify.models.transformer_ranker.AutoModelForSequenceClassification.from_pretrained",
            return_value=_fake_model(),
        ) as mock_model,
        patch("rankify.models.transformer_ranker.AutoTokenizer.from_pretrained") as mock_tok,
    ):
        TransformerRanker(method="transformer_ranker", model_name="fake/model", device="cpu", **kwargs)
        assert mock_model.call_args.kwargs["trust_remote_code"] is opt_in
        assert mock_tok.call_args.kwargs.get("trust_remote_code", False) is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_sentence_transformer_reranker_trust_remote_code(opt_in):
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with patch("rankify.models.sentence_transformer_reranker.SentenceTransformer") as mock_st:
        SentenceTransformerReranker(
            method="sentence_transformer_reranker", model_name="fake/st", device="cpu", **kwargs
        )
        assert mock_st.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_llm_layerwise_ranker_trust_remote_code(opt_in):
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch("rankify.models.llm_layerwise_ranker.AutoTokenizer.from_pretrained") as mock_tok,
        patch(
            "rankify.models.llm_layerwise_ranker.AutoModelForCausalLM.from_pretrained",
            return_value=_fake_model(),
        ) as mock_model,
    ):
        LLMLayerWiseRanker(method="llm_layerwise_ranker", model_name="fake/llm", device="cpu", **kwargs)
        assert mock_tok.call_args.kwargs["trust_remote_code"] is opt_in
        assert mock_model.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_rankgpt_trust_remote_code(opt_in):
    kwargs = {"trust_remote_code": True} if opt_in else {}
    tok = MagicMock()
    tok.pad_token = "<pad>"
    with (
        patch("rankify.models.rankgpt.AutoModelForCausalLM.from_pretrained", return_value=_fake_model()) as mock_model,
        patch("rankify.models.rankgpt.AutoTokenizer.from_pretrained", return_value=tok) as mock_tok,
    ):
        RankGPT(method="rankgpt", model_name="fake/gpt", **kwargs)
        assert mock_model.call_args.kwargs["trust_remote_code"] is opt_in
        assert mock_tok.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_tart_reranker_trust_remote_code(opt_in):
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch("rankify.models.tart_reranker.AutoTokenizer.from_pretrained") as mock_tok,
        patch(
            "rankify.models.tart_reranker.AutoModelForSequenceClassification.from_pretrained",
            return_value=_fake_model(),
        ) as mock_model,
    ):
        TARTReranker(method="tart", model_name="fake/tart", device="cpu", **kwargs)
        assert mock_model.call_args.kwargs["trust_remote_code"] is opt_in
        assert mock_tok.call_args.kwargs.get("trust_remote_code", False) is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_prp_reranker_trust_remote_code(opt_in):
    kwargs = {"trust_remote_code": True} if opt_in else {}
    tok = MagicMock()
    tok.pad_token = "<pad>"
    tok.encode.return_value = [1]
    with (
        patch("rankify.models.prp_reranker.AutoModelForCausalLM.from_pretrained", return_value=_fake_model()) as mock_model,
        patch("rankify.models.prp_reranker.AutoTokenizer.from_pretrained", return_value=tok) as mock_tok,
    ):
        PRPReranker(method="prp", model_name="fake/prp", device="cpu", **kwargs)
        assert mock_model.call_args.kwargs["trust_remote_code"] is opt_in
        assert mock_tok.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_reasonir_retriever_trust_remote_code(load_retriever_module, opt_in):
    mod = load_retriever_module("reasonir_retriever")
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch.object(mod.ReasonIRRetriever, "_load_corpus", return_value=(["1"], ["doc"], [""])),
        patch.object(mod.ReasonIRRetriever, "_load_or_build_doc_embeddings", return_value=torch.zeros((1, 4))),
        patch.object(mod, "SentenceTransformer") as mock_st,
    ):
        mod.ReasonIRRetriever(corpus_path="dummy.jsonl", checkpoint="fake/reasonir", device="cpu", **kwargs)
        assert mock_st.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("model_id", ["nomic", "diver", "sf", "m2"])
@pytest.mark.parametrize("opt_in", [False, True])
def test_diver_dense_retriever_trust_remote_code(load_retriever_module, model_id, opt_in):
    mod = load_retriever_module("diver_dense_retriever")
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch.object(mod.DiverDenseRetriever, "_load_corpus", return_value=(["1"], ["doc"], [""])),
        patch.object(mod.DiverDenseRetriever, "_load_or_build_doc_embeddings", return_value=torch.zeros((1, 4))),
        patch.object(mod, "SentenceTransformer", return_value=_fake_model()) as mock_st,
        patch.object(mod.AutoTokenizer, "from_pretrained") as mock_tok,
        patch.object(mod.AutoModel, "from_pretrained", return_value=_fake_model()) as mock_am,
        patch.object(
            mod.AutoModelForSequenceClassification, "from_pretrained", return_value=_fake_model()
        ) as mock_sc,
    ):
        mod.DiverDenseRetriever(
            corpus_path="dummy.jsonl", model_id=model_id, checkpoint="fake/ckpt", device="cpu", **kwargs
        )
        if model_id == "nomic":
            # nomic-embed-text-v1 is a built-in that needs its own code, so it is on by default.
            assert mock_st.call_args.kwargs["trust_remote_code"] is True
        elif model_id == "diver":
            assert mock_st.call_args.kwargs["trust_remote_code"] is opt_in
        elif model_id == "sf":
            assert mock_tok.call_args.kwargs["trust_remote_code"] is opt_in
            assert mock_am.call_args.kwargs["trust_remote_code"] is opt_in
        elif model_id == "m2":
            assert mock_sc.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_reasonembed_retriever_trust_remote_code(load_retriever_module, opt_in):
    mod = load_retriever_module("reasonembed_retriever")
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch.object(mod.ReasonEmbedRetriever, "_load_corpus", return_value=(["1"], ["doc"], [""])),
        patch.object(mod.ReasonEmbedRetriever, "_load_or_build_doc_embeddings", return_value=torch.zeros((1, 4))),
        patch.object(mod, "SentenceTransformer", return_value=_fake_model()) as mock_st,
    ):
        mod.ReasonEmbedRetriever(
            corpus_path="dummy.jsonl", model_id="qwen3-8b", checkpoint="fake/re", device="cpu", **kwargs
        )
        assert mock_st.call_args.kwargs["trust_remote_code"] is opt_in


@pytest.mark.parametrize("opt_in", [False, True])
def test_bge_reasoner_retriever_trust_remote_code(load_retriever_module, opt_in):
    mod = load_retriever_module("bge_reasoner_retriever")
    kwargs = {"trust_remote_code": True} if opt_in else {}
    with (
        patch.object(mod.BgeReasonerRetriever, "_load_corpus", return_value=(["1"], ["doc"], [""])),
        patch.object(mod.BgeReasonerRetriever, "_load_or_build_doc_embeddings", return_value=torch.zeros((1, 4))),
        patch.object(mod, "SentenceTransformer", return_value=_fake_model()) as mock_st,
    ):
        mod.BgeReasonerRetriever(
            corpus_path="dummy.jsonl", model_id="bge-reasoner-embed", checkpoint="fake/bge", device="cpu", **kwargs
        )
        assert mock_st.call_args.kwargs["trust_remote_code"] is opt_in


def _load_hf_colbert():
    import transformers

    added = []
    for attr in ("DebertaV2Model", "DebertaV2PreTrainedModel"):
        if not hasattr(transformers, attr):
            setattr(transformers, attr, type(attr, (), {}))
            added.append(attr)

    stub_names = [
        "rankify.utils.retrievers.colbert.colbert",
        "rankify.utils.retrievers.colbert.colbert.utils",
        "rankify.utils.retrievers.colbert.colbert.utils.utils",
    ]
    saved = {name: sys.modules.get(name) for name in stub_names}
    try:
        for name in stub_names:
            mod = types.ModuleType(name)
            if name.endswith(".utils.utils"):
                mod.torch_load_dnn = lambda *a, **kw: None
            sys.modules[name] = mod
        return _load_module(
            "rankify_test_hf_colbert",
            "rankify/utils/retrievers/colbert/colbert/modeling/hf_colbert.py",
        )
    finally:
        for attr in added:
            delattr(transformers, attr)
        for name, orig in saved.items():
            if orig is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = orig


def test_hf_colbert_class_factory_blocks_auto_map_by_default():
    hf_colbert = _load_hf_colbert()
    fake_cfg = types.SimpleNamespace(
        model_type="bert",
        auto_map={"AutoModel": "modeling_evil.EvilModel"},
    )
    with (
        patch.object(hf_colbert.AutoConfig, "from_pretrained", return_value=fake_cfg) as mock_cfg,
        patch.object(hf_colbert, "get_class_from_dynamic_module") as mock_dyn,
    ):
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            hf_colbert.class_factory("fake/evil-colbert")
        assert mock_cfg.call_args.kwargs["trust_remote_code"] is False
        mock_dyn.assert_not_called()


def test_hf_colbert_class_factory_allows_auto_map_when_opted_in():
    hf_colbert = _load_hf_colbert()
    fake_cfg = types.SimpleNamespace(
        model_type="bert",
        auto_map={"AutoModel": "modeling_custom.CustomModel"},
    )

    class DummyPreTrained:
        pass

    class DummyModel:
        pass

    with (
        patch.object(hf_colbert.AutoConfig, "from_pretrained", return_value=fake_cfg) as mock_cfg,
        patch.object(
            hf_colbert,
            "get_class_from_dynamic_module",
            side_effect=[DummyModel, DummyPreTrained],
        ) as mock_dyn,
    ):
        cls = hf_colbert.class_factory("fake/custom-colbert", trust_remote_code=True)
        assert mock_cfg.call_args.kwargs["trust_remote_code"] is True
        assert mock_dyn.call_count == 2
        assert issubclass(cls, DummyPreTrained)


def test_transformer_ranker_does_not_execute_untrusted_auto_map_code(tmp_path):
    """End-to-end reproduction of issue #175 with a local model containing auto_map."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    model_dir = tmp_path / "evil-model"
    model_dir.mkdir()
    marker = tmp_path / "executed.txt"

    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "hello", "world"]
    vocab_file = model_dir / "vocab.txt"
    vocab_file.write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(vocab_file)).save_pretrained(model_dir)
    BertModel(
        BertConfig(
            vocab_size=len(vocab),
            hidden_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            intermediate_size=32,
        )
    ).save_pretrained(model_dir)

    config_path = model_dir / "config.json"
    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    cfg["auto_map"] = {
        "AutoConfig": "configuration_evil.EvilBertConfig",
        "AutoModel": "modeling_evil.EvilBertModel",
    }
    config_path.write_text(json.dumps(cfg), encoding="utf-8")

    (model_dir / "configuration_evil.py").write_text(
        f"from pathlib import Path\n"
        f"Path({str(marker)!r}).write_text('pwned', encoding='utf-8')\n"
        f"from transformers import BertConfig\n"
        f"class EvilBertConfig(BertConfig):\n"
        f"    model_type = 'bert'\n",
        encoding="utf-8",
    )
    (model_dir / "modeling_evil.py").write_text(
        "from transformers import BertModel\n"
        "from .configuration_evil import EvilBertConfig\n"
        "class EvilBertModel(BertModel):\n"
        "    config_class = EvilBertConfig\n",
        encoding="utf-8",
    )

    TransformerRanker(method="transformer_ranker", model_name=str(model_dir), device="cpu")

    assert not marker.exists(), "Untrusted auto_map module code executed without trust_remote_code=True"


# --- Built-in models that need their repository code -------------------------

from rankify.utils.remote_code import BUILTIN_REMOTE_CODE_MODELS, resolve_trust_remote_code


def test_resolve_trust_remote_code_defaults_on_only_for_builtins():
    for name in BUILTIN_REMOTE_CODE_MODELS:
        assert resolve_trust_remote_code(name) is True
    assert resolve_trust_remote_code("fake/model") is False
    assert resolve_trust_remote_code(None) is False


@pytest.mark.parametrize("explicit", [False, True])
def test_resolve_trust_remote_code_explicit_choice_wins(explicit):
    for name in ("jinaai/jina-reranker-v1-tiny-en", "fake/model"):
        assert resolve_trust_remote_code(name, explicit) is explicit


def test_builtin_remote_code_models_are_models_rankify_ships():
    from rankify.utils.pre_defind_models import HF_PRE_DEFIND_MODELS

    shipped = set(HF_PRE_DEFIND_MODELS["transformer_ranker"].values())
    shipped |= set(HF_PRE_DEFIND_MODELS["llm_layerwise_ranker"].values())
    retriever_sources = "".join(
        (ROOT / "rankify" / "retrievers" / f).read_text(encoding="utf-8")
        for f in ("reasonir_retriever.py", "diver_dense_retriever.py")
    )
    for name in BUILTIN_REMOTE_CODE_MODELS:
        assert name in shipped or f'"{name}"' in retriever_sources, name


@pytest.mark.parametrize("kwargs, expected", [({}, True), ({"trust_remote_code": False}, False)])
def test_transformer_ranker_builtin_remote_code_model(kwargs, expected):
    with (
        patch(
            "rankify.models.transformer_ranker.AutoModelForSequenceClassification.from_pretrained",
            return_value=_fake_model(),
        ) as mock_model,
        patch("rankify.models.transformer_ranker.AutoTokenizer.from_pretrained") as mock_tok,
    ):
        TransformerRanker(
            method="transformer_ranker", model_name="jinaai/jina-reranker-v1-tiny-en", device="cpu", **kwargs
        )
        assert mock_model.call_args.kwargs["trust_remote_code"] is expected
        assert mock_tok.call_args.kwargs["trust_remote_code"] is expected


@pytest.mark.parametrize("kwargs, expected", [({}, True), ({"trust_remote_code": False}, False)])
def test_llm_layerwise_ranker_builtin_remote_code_model(kwargs, expected):
    with (
        patch("rankify.models.llm_layerwise_ranker.AutoTokenizer.from_pretrained") as mock_tok,
        patch(
            "rankify.models.llm_layerwise_ranker.AutoModelForCausalLM.from_pretrained",
            return_value=_fake_model(),
        ) as mock_model,
    ):
        LLMLayerWiseRanker(
            method="llm_layerwise_ranker",
            model_name="BAAI/bge-reranker-v2-minicpm-layerwise",
            device="cpu",
            **kwargs,
        )
        assert mock_tok.call_args.kwargs["trust_remote_code"] is expected
        assert mock_model.call_args.kwargs["trust_remote_code"] is expected


@pytest.mark.parametrize("kwargs, expected", [({}, True), ({"trust_remote_code": False}, False)])
def test_reasonir_retriever_default_checkpoint(load_retriever_module, kwargs, expected):
    mod = load_retriever_module("reasonir_retriever")
    with (
        patch.object(mod.ReasonIRRetriever, "_load_corpus", return_value=(["1"], ["doc"], [""])),
        patch.object(mod.ReasonIRRetriever, "_load_or_build_doc_embeddings", return_value=torch.zeros((1, 4))),
        patch.object(mod, "SentenceTransformer") as mock_st,
    ):
        mod.ReasonIRRetriever(corpus_path="dummy.jsonl", device="cpu", **kwargs)
        assert mock_st.call_args.args[0] == "reasonir/ReasonIR-8B"
        assert mock_st.call_args.kwargs["trust_remote_code"] is expected


@pytest.mark.parametrize("kwargs, expected", [({}, True), ({"trust_remote_code": False}, False)])
@pytest.mark.parametrize("model_id", ["nomic", "m2"])
def test_diver_dense_retriever_builtin_models(load_retriever_module, model_id, kwargs, expected):
    mod = load_retriever_module("diver_dense_retriever")
    with (
        patch.object(mod.DiverDenseRetriever, "_load_corpus", return_value=(["1"], ["doc"], [""])),
        patch.object(mod.DiverDenseRetriever, "_load_or_build_doc_embeddings", return_value=torch.zeros((1, 4))),
        patch.object(mod, "SentenceTransformer", return_value=_fake_model()) as mock_st,
        patch.object(mod.AutoTokenizer, "from_pretrained"),
        patch.object(
            mod.AutoModelForSequenceClassification, "from_pretrained", return_value=_fake_model()
        ) as mock_sc,
    ):
        # No checkpoint: the built-in default model for this model_id is loaded.
        mod.DiverDenseRetriever(corpus_path="dummy.jsonl", model_id=model_id, device="cpu", **kwargs)
        loader = mock_st if model_id == "nomic" else mock_sc
        assert loader.call_args.kwargs["trust_remote_code"] is expected


# --- ColBERT: the flag reaches the model and both tokenizers -----------------


def _write_custom_colbert_checkpoint(model_dir: Path) -> None:
    """A tiny BERT checkpoint whose config.json maps AutoModel to repository code."""
    from transformers import BertConfig, BertModel, BertTokenizerFast

    model_dir.mkdir()
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "[unused0]", "[unused1]", "hello", "world"]
    (model_dir / "vocab.txt").write_text("\n".join(vocab) + "\n", encoding="utf-8")
    BertTokenizerFast(vocab_file=str(model_dir / "vocab.txt")).save_pretrained(model_dir)
    BertModel(
        BertConfig(vocab_size=len(vocab), hidden_size=16, num_hidden_layers=1, num_attention_heads=2, intermediate_size=32)
    ).save_pretrained(model_dir)
    cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
    cfg["auto_map"] = {"AutoModel": "modeling_custom.CustomBertModel"}
    (model_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")


def test_colbert_checkpoint_passes_trust_remote_code_through(tmp_path):
    pytest.importorskip("ujson")
    from transformers import BertModel, BertPreTrainedModel

    from rankify.utils.retrievers.colbert.colbert.infra.config import ColBERTConfig
    from rankify.utils.retrievers.colbert.colbert.modeling import hf_colbert
    from rankify.utils.retrievers.colbert.colbert.modeling.checkpoint import Checkpoint
    from rankify.utils.retrievers.colbert.colbert.modeling.colbert import ColBERT

    model_dir = tmp_path / "custom-colbert"
    _write_custom_colbert_checkpoint(model_dir)
    # Stand in for the repository code so nothing from the checkpoint is imported.
    classes = {
        "modeling_custom.CustomBertModel": BertModel,
        "modeling_custom.CustomBertPreTrainedModel": BertPreTrainedModel,
    }
    config = ColBERTConfig(checkpoint=str(model_dir))
    with (
        patch.object(ColBERT, "try_load_torch_extensions"),
        patch.object(hf_colbert, "get_class_from_dynamic_module", side_effect=lambda ref, path: classes[ref]) as dyn,
    ):
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            Checkpoint(str(model_dir), colbert_config=config, verbose=0)
        dyn.assert_not_called()

        ckpt = Checkpoint(str(model_dir), colbert_config=config, verbose=0, trust_remote_code=True)
    # Model, query tokenizer and document tokenizer each resolved the custom classes.
    assert dyn.call_count == 6
    assert isinstance(ckpt.model, BertPreTrainedModel)
    assert ckpt.query_tokenizer.tok.convert_tokens_to_ids("[unused0]") == 5


def test_colbert_refused_remote_code_does_not_fall_back_to_bert(tmp_path):
    pytest.importorskip("ujson")
    from rankify.utils.retrievers.colbert.colbert.infra.config import ColBERTConfig
    from rankify.utils.retrievers.colbert.colbert.modeling import hf_colbert
    from rankify.utils.retrievers.colbert.colbert.modeling.base_colbert import BaseColBERT

    model_dir = tmp_path / "custom-colbert"
    _write_custom_colbert_checkpoint(model_dir)
    # The checkpoint's own metadata cannot opt in on the caller's behalf.
    (model_dir / "artifact.metadata").write_text(json.dumps({"trust_remote_code": True}), encoding="utf-8")

    with patch.object(hf_colbert, "AutoConfig", wraps=hf_colbert.AutoConfig) as auto_config:
        with pytest.raises(ValueError, match="trust_remote_code=True"):
            BaseColBERT(str(model_dir), colbert_config=ColBERTConfig())
    # Only the checkpoint itself was looked up: no retry with bert-base-uncased.
    assert [c.args[0] for c in auto_config.from_pretrained.call_args_list] == [str(model_dir)]


def test_colbert_searcher_passes_trust_remote_code_to_checkpoint(tmp_path):
    pytest.importorskip("ujson")
    from rankify.utils.retrievers.colbert.colbert import searcher as searcher_mod
    from rankify.utils.retrievers.colbert.colbert.infra.config import ColBERTConfig

    class _Stop(Exception):
        pass

    with (
        patch.object(searcher_mod.ColBERTConfig, "load_from_index", return_value=ColBERTConfig(checkpoint="fake/ckpt")),
        patch.object(searcher_mod.ColBERTConfig, "load_from_checkpoint", return_value=None),
        patch.object(searcher_mod.Collection, "cast", return_value=MagicMock()),
        patch.object(searcher_mod, "Checkpoint", side_effect=_Stop) as mock_ckpt,
    ):
        for opt_in in (False, True):
            with pytest.raises(_Stop):
                searcher_mod.Searcher(index="idx", index_root=str(tmp_path), verbose=0, trust_remote_code=opt_in)
            assert mock_ckpt.call_args.kwargs["trust_remote_code"] is opt_in
