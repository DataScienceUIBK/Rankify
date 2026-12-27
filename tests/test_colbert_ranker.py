"""Regression tests for ColBERT passage batching, without downloading a checkpoint."""

from unittest.mock import patch

import pytest
import torch
from transformers import BertTokenizerFast

from rankify.models import colbert_ranker


@pytest.fixture
def ranker(tmp_path):
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]"]
    vocab.extend(["[unused0]", "[unused1]", "x", "target"])
    (tmp_path / "vocab.txt").write_text("\n".join(vocab), encoding="utf-8")

    def embed(input_ids, **kwargs):
        # Exact token matches score one, so a dropped word changes MaxSim.
        return torch.nn.functional.one_hot(input_ids, num_classes=len(vocab)).float()

    model = colbert_ranker.ColBERTReranker.__new__(colbert_ranker.ColBERTReranker)
    model.tokenizer = BertTokenizerFast.from_pretrained(tmp_path, local_files_only=True)
    model.model = embed
    model.device = "cpu"
    model.query_token_id = vocab.index("[unused0]")
    model.document_token_id = vocab.index("[unused1]")
    model.query_max_length = 32
    model.doc_max_length = 96
    model.normalize = True
    model.batch_size = 2
    return model


@pytest.mark.parametrize("words", [30, 62])
def test_marker_does_not_displace_last_word_at_padding_boundary(ranker, words):
    # With [CLS] and [SEP] the passage fills exactly 32 or 64 tokens before [D].
    passage = "x " * (words - 1) + "target"
    alone = ranker._colbert_rank("target", [passage])
    together = ranker._colbert_rank("target", [passage, "x " * 80])

    assert alone[0] > together[1]
    assert alone[0] == together[0]


def test_maxsim_respects_batch_size_and_preserves_passage_order(ranker):
    passages = ["x", "x target", "x " * 110 + "target", "target", "x"]
    ranker.batch_size = len(passages)
    expected = ranker._colbert_rank("target", passages)

    ranker.batch_size = 2
    with patch.object(
        colbert_ranker, "_colbert_score", wraps=colbert_ranker._colbert_score
    ) as score:
        actual = ranker._colbert_rank("target", passages)

    assert [call.args[1].shape[0] for call in score.call_args_list] == [2, 2, 1]
    assert actual == expected
    assert actual[2] == actual[0] < actual[1]  # The last word exceeds the model limit.
