"""A download that breaks off must not be taken for the finished file on the next run."""

import http.server
import importlib.util
import io
import sys
import tarfile
import threading
import types
import zipfile
from pathlib import Path
from unittest import mock

import pytest
import requests
import torch  # noqa: F401 - avoid reloading torch inside mock.patch.dict

from rankify.dataset.dataset import Dataset
from rankify.utils.dataset import download as dataset_download

REPO_ROOT = Path(__file__).resolve().parents[1]
ROWS = 500
PASSAGES = "id\ttext\ttitle\n" + "".join(f"{i}\tpassage {i}\ttitle {i}\n" for i in range(1, ROWS + 1))


def _zip(files):
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def _tar(files):
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as archive:
        for name, content in files.items():
            member = tarfile.TarInfo(name)
            member.size = len(content)
            archive.addfile(member, io.BytesIO(content.encode()))
    return buffer.getvalue()


INDEX = {"index.bin": "x" * 20000, "docid": "1\n2\n"}


class _Server:
    """Local file server that can answer properly, break off halfway, or fail."""

    def __init__(self):
        self.mode = "ok"
        self.requests = 0
        files = {
            "/passages.tsv": PASSAGES.encode(),
            "/index.zip": _zip(INDEX),
            "/index.tar": _tar(INDEX),
        }
        server = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                server.requests += 1
                body = files[self.path]
                if server.mode == "error":
                    self.send_response(503)
                    self.end_headers()
                    self.wfile.write(b"Service unavailable")
                    return
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body if server.mode == "ok" else body[: len(body) // 3])

        self._http = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self._http.server_port}"
        threading.Thread(target=self._http.serve_forever, args=(0.01,), daemon=True).start()

    def close(self):
        self._http.shutdown()
        self._http.server_close()


@pytest.fixture
def server(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    server = _Server()
    yield server
    server.close()


def _retriever_module(name):
    """Load one retriever module without pyserini, h5py and the ColBERT package."""

    class Stub(types.ModuleType):
        def __getattr__(self, attribute):
            if attribute.startswith("__"):
                raise AttributeError(attribute)
            return type(attribute, (), {})

    package = types.ModuleType("rankify.retrievers")
    package.__path__ = [str(REPO_ROOT / "rankify" / "retrievers")]
    stubs = {"rankify.retrievers": package}
    for stub in (
        "h5py",
        "pyserini",
        "pyserini.eval",
        "pyserini.eval.evaluate_dpr_retrieval",
        "pyserini.search",
        "pyserini.search.faiss",
        "rankify.utils.retrievers.colbert",
        "rankify.utils.retrievers.colbert.colbert",
        "rankify.utils.retrievers.colbert.colbert.infra",
    ):
        stubs[stub] = Stub(stub)
    full_name = f"rankify.retrievers.{name}"
    with mock.patch.dict(sys.modules, stubs):
        spec = importlib.util.spec_from_file_location(
            full_name, REPO_ROOT / "rankify" / "retrievers" / f"{name}.py"
        )
        module = importlib.util.module_from_spec(spec)
        sys.modules[full_name] = module
        spec.loader.exec_module(module)
        return module


def _index_manager(cache_dir, configs):
    manager = _retriever_module("index_manager").IndexManager(cache_dir=str(cache_dir))
    manager.index_configs = configs
    return manager


broken = pytest.mark.parametrize("failure", ["cut", "error"])


@broken
def test_passages_of_a_dataset(server, tmp_path, failure):
    dataset = Dataset("bm25", "nq-dev")
    dataset.PASSAGES_URL = server.url + "/passages.tsv"
    dataset.PASSAGES_FILE = str(tmp_path / "psgs_w100.tsv")

    server.mode = failure
    with pytest.raises(requests.RequestException):
        dataset._ensure_passages_downloaded()
    server.mode = "ok"
    dataset._ensure_passages_downloaded()

    assert len(dataset._load_passages_mapping()) == ROWS


@broken
def test_dataset_file(server, tmp_path, monkeypatch, failure):
    monkeypatch.setenv("RERANKING_CACHE_DIR", str(tmp_path))
    entry = {"filename": "nq.tsv", "url": [server.url + "/passages.tsv"]}
    monkeypatch.setattr(dataset_download, "HF_PRE_DEFIND_DATASET", {"bm25": {"nq-dev": entry}})
    download = dataset_download.DownloadManger.download

    server.mode = failure
    with pytest.raises(requests.RequestException):
        download("bm25", "nq-dev", force_download=False)
    server.mode = "ok"
    path = Path(download("bm25", "nq-dev", force_download=False))
    assert path.read_text() == PASSAGES

    # A failed refresh keeps the copy that is already there
    server.mode = failure
    with pytest.raises(requests.RequestException):
        download("bm25", "nq-dev", force_download=True)
    assert path.read_text() == PASSAGES
    assert [p.name for p in path.parent.iterdir()] == ["nq.tsv"]


@pytest.mark.parametrize("name, cls", [
    ("bge_retriever", "BGERetriever"),
    ("colbert_retriever", "ColBERTRetriever"),
    ("contriever_retriever", "ContrieverRetriever"),
    ("dense_retriever", "DenseRetriever"),
])
@broken
def test_passages_of_a_retriever(server, tmp_path, name, cls, failure):
    module = _retriever_module(name)
    retriever = getattr(module, cls).__new__(getattr(module, cls))
    method = name.split("_")[0]
    config = {"passages_url": server.url + "/passages.tsv", "urls": [], "url": None}
    retriever.index_manager = _index_manager(tmp_path, {method: {"wiki": config}})
    retriever.index_type = "wiki"
    retriever.index_folder = None
    retriever.is_custom_index = False
    retriever.index_path = str(tmp_path / "index")
    if name == "dense_retriever":
        retriever.MSMARCO_CORPUS_URL = server.url + "/passages.tsv"
        run, target = retriever._load_msmarco_corpus, "msmarco-passage-corpus.tsv"
    else:
        run, target = retriever._ensure_index_and_passages_downloaded, "passages.tsv"

    server.mode = failure
    with pytest.raises(requests.RequestException):
        run()
    server.mode = "ok"
    run()

    assert (tmp_path / target).read_text() == PASSAGES


def _unpacked(folder):
    return {p.name: p.read_text() for p in Path(folder).iterdir()}


@broken
def test_index_archive(server, tmp_path, failure):
    config = {"url": server.url + "/index.zip", "prebuilt": None}
    manager = _index_manager(tmp_path, {"bm25": {"msmarco": config}})

    server.mode = failure
    with pytest.raises(requests.RequestException):
        manager.get_index_path("bm25", "msmarco")
    server.mode = "ok"
    path = manager.get_index_path("bm25", "msmarco")
    assert _unpacked(path) == INDEX

    # A finished index is used as it is
    before = server.requests
    assert manager.get_index_path("bm25", "msmarco") == path
    assert server.requests == before


def test_index_that_was_only_partly_unpacked(server, tmp_path, monkeypatch):
    config = {"url": server.url + "/index.zip", "prebuilt": None}
    manager = _index_manager(tmp_path, {"bm25": {"msmarco": config}})
    open_member = zipfile.ZipFile.open

    def stop_at_second_file(archive, member, *args, **kwargs):
        if getattr(member, "filename", member) == "docid":
            raise KeyboardInterrupt
        return open_member(archive, member, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(zipfile.ZipFile, "open", stop_at_second_file)
        with pytest.raises(KeyboardInterrupt):
            manager.get_index_path("bm25", "msmarco")

    assert _unpacked(manager.get_index_path("bm25", "msmarco")) == INDEX


def test_index_folder_left_empty_by_an_earlier_failure(server, tmp_path):
    config = {"url": server.url + "/index.zip", "prebuilt": None}
    manager = _index_manager(tmp_path, {"bm25": {"msmarco": config}})
    (tmp_path / "index" / "bm25_msmarco").mkdir(parents=True)
    (tmp_path / "temp").mkdir()
    (tmp_path / "temp" / "index.zip").write_bytes(_zip(INDEX)[:5000])

    assert _unpacked(manager.get_index_path("bm25", "msmarco")) == INDEX


@pytest.mark.parametrize("archive", ["index.tar", "index.zip"])
@broken
def test_contriever_embeddings(server, tmp_path, archive, failure):
    module = _retriever_module("contriever_retriever")
    retriever = module.ContrieverRetriever.__new__(module.ContrieverRetriever)
    config = {"url": f"{server.url}/{archive}"}
    retriever.index_manager = _index_manager(tmp_path, {"contriever": {"msmarco": config}})
    retriever.index_type = "msmarco"
    retriever.index_path = str(tmp_path / "index" / "contriever_index_msmarco")

    server.mode = failure
    with pytest.raises(requests.RequestException):
        retriever._ensure_index_and_passages_downloaded()
    server.mode = "ok"
    retriever._ensure_index_and_passages_downloaded()

    assert _unpacked(retriever.index_path) == INDEX
