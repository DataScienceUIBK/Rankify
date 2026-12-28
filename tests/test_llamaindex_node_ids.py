"""Node IDs returned by the LlamaIndex integration."""

import pytest

pytest.importorskip("llama_index.core")

from rankify.dataset.dataset import Context
from rankify.integrations import LlamaIndexRetriever


class StubRetriever:
    def __init__(self, ids):
        self.ids = ids

    def retrieve(self, documents):
        for document in documents:
            document.contexts = [
                Context(id=context_id, title="", text=f"passage {n}", score=1.0)
                for n, context_id in enumerate(self.ids)
            ]
        return documents


def retrieve(ids):
    retriever = LlamaIndexRetriever()
    retriever._retriever = StubRetriever(ids)
    return retriever.retrieve("question")


@pytest.mark.parametrize(
    "ids, expected",
    [
        ([7, 0], ["7", "0"]),
        (["doc_1", "doc_2"], ["doc_1", "doc_2"]),
    ],
    ids=["integers", "strings"],
)
def test_nodes_keep_the_context_ids(ids, expected):
    nodes = retrieve(ids)
    assert [node.node.node_id for node in nodes] == expected
    assert [node.node.text for node in nodes] == ["passage 0", "passage 1"]


def test_contexts_without_an_id_get_unique_node_ids():
    node_ids = [node.node.node_id for node in retrieve([None, ""]) + retrieve([None])]
    assert all(node_ids)
    assert len(set(node_ids)) == 3
