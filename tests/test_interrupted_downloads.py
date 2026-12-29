"""A download that breaks off must not be taken for the finished file on the next run."""

import http.server
import threading
from pathlib import Path

import pytest
import requests

from rankify.dataset.dataset import Dataset
from rankify.utils.dataset import download as dataset_download

ROWS = 500
PASSAGES = "id\ttext\ttitle\n" + "".join(f"{i}\tpassage {i}\ttitle {i}\n" for i in range(1, ROWS + 1))


class _Server:
    """Local file server that can answer properly, break off halfway, or fail."""

    def __init__(self):
        self.mode = "ok"
        self.requests = 0
        files = {"/passages.tsv": PASSAGES.encode()}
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
