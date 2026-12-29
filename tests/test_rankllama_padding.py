"""RankLLaMA scores must not depend on how passages are grouped into batches."""

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForSequenceClassification, PreTrainedTokenizerFast

from rankify.dataset.dataset import Answer, Context, Document, Question

peft = pytest.importorskip("peft")

from rankify.models.rankllama_reranker import RankLLaMAReranker  # noqa: E402

QUERY = "capital of france"
# Different lengths, so every passage but the longest is padded.
PASSAGES = [
    "paris is the capital of france",
    "tokyo",
    "japan is a very large old city in the old capital of the city of tokyo",
]


@pytest.fixture
def make_adapter(tmp_path):
    """Save a tiny random Llama and a LoRA adapter for it; the tokenizer has no pad token, like Llama 2's."""

    def make(pad_token_id):
        # Question adds a "?" to the query, so the vocabulary needs one too.
        words = sorted(set(f"query document : ? {QUERY} {' '.join(PASSAGES)}".split()))
        vocab = {word: i for i, word in enumerate(["<unk>", "<s>", "</s>", *words])}
        tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
        tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()

        torch.manual_seed(0)
        model = LlamaForSequenceClassification(
            LlamaConfig(
                vocab_size=len(vocab),
                hidden_size=32,
                intermediate_size=64,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_labels=1,
                pad_token_id=pad_token_id,
            )
        )
        base = str(tmp_path / "base")
        model.save_pretrained(base)
        PreTrainedTokenizerFast(
            tokenizer_object=tokenizer,
            unk_token="<unk>",
            bos_token="<s>",
            eos_token="</s>",
            model_input_names=["input_ids", "attention_mask"],
        ).save_pretrained(base)

        adapter = str(tmp_path / "adapter")
        lora = peft.LoraConfig(task_type="SEQ_CLS", target_modules=["q_proj", "v_proj"], r=4)
        peft.get_peft_model(LlamaForSequenceClassification.from_pretrained(base), lora).save_pretrained(adapter)
        return adapter

    return make


def _scores(adapter, batch_size):
    reranker = RankLLaMAReranker(method="rankllama", model_name=adapter, device="cpu", batch_size=batch_size)
    contexts = [Context(id=str(i), text=text) for i, text in enumerate(PASSAGES)]
    document = Document(question=Question(QUERY), answers=Answer([]), contexts=contexts)
    ranked = reranker.rank([document])[0].reorder_contexts
    return [context.score for context in sorted(ranked, key=lambda context: context.id)]


@pytest.mark.parametrize("pad_token_id", [None, 0], ids=["no_pad_id", "other_pad_id"])
def test_batched_scores_match_one_at_a_time(make_adapter, pad_token_id):
    adapter = make_adapter(pad_token_id)
    # A batch of one is never padded, so its scores are the reference.
    expected = _scores(adapter, batch_size=1)
    assert len({round(score, 3) for score in expected}) == len(PASSAGES)

    assert _scores(adapter, batch_size=3) == pytest.approx(expected, abs=1e-4)
