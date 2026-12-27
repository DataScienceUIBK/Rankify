"""Context IDs in the REST API responses."""

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("uvicorn")

from fastapi.testclient import TestClient

from rankify.dataset.dataset import Context
from rankify.server.server import RankifyServer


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


class StubReranker:
    def rank(self, documents):
        for document in documents:
            document.reorder_contexts = list(reversed(document.contexts))
        return documents


class StubGenerator:
    def generate(self, documents):
        return ["answer"] * len(documents)


def post(path, ids):
    server = RankifyServer(generator="basic-rag")

    def initialize():
        server._retriever = StubRetriever(ids)
        server._reranker = StubReranker()
        server._generator = StubGenerator()

    server._initialize_components = initialize
    body = {"query": "question"}
    if path == "/rerank":
        body["documents"] = [{"id": i, "text": f"passage {n}"} for n, i in enumerate(ids)]
    with TestClient(server.create_app(), raise_server_exceptions=False) as client:
        response = client.post(path, json=body)
    assert response.status_code == 200, response.text
    payload = response.json()
    contexts = payload["contexts"] if path == "/rag" else payload["documents"]
    return {context["text"]: context["id"] for context in contexts}


@pytest.mark.parametrize("path", ["/retrieve", "/rerank", "/rag"])
@pytest.mark.parametrize(
    "ids, expected",
    [
        ([7, 8], ["7", "8"]),
        (["doc_1", 0, "doc_2"], ["doc_1", "0", "doc_2"]),
        (["doc_1", "doc_2"], ["doc_1", "doc_2"]),
    ],
    ids=["integers", "zero", "strings"],
)
def test_response_keeps_context_ids(path, ids, expected):
    assert post(path, ids) == {f"passage {n}": i for n, i in enumerate(expected)}


def test_context_without_id_gets_its_position():
    assert post("/retrieve", [None, ""]) == {"passage 0": "0", "passage 1": "1"}
