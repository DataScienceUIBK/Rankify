"""A download that is killed cannot clean up after itself, so the next one has to."""

import http.server
import importlib.util
import io
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "rankify" / "utils" / "file_download.py"


def _write_buffer_size():
    """Python buffers file writes by the block size of the file system (4 MiB on GPFS)."""
    with tempfile.TemporaryFile() as probe:
        block_size = getattr(os.fstat(probe.fileno()), "st_blksize", 0)  # Not on Windows
    return max(block_size, io.DEFAULT_BUFFER_SIZE)


# More than one write buffer, so part of the file is on disk while the download hangs
CONTENT = b"0123456789" * (2 * _write_buffer_size() // 10 + 1)


def _load(path):
    spec = importlib.util.spec_from_file_location("file_download", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


download_file = _load(SOURCE).download_file


@pytest.fixture
def server(monkeypatch):
    """File server whose first answer stops before the end until `finish` is set."""
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    finish = threading.Event()
    answers = iter([True])

    class Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            # Decided before sending: the client may be killed while data is still on its way
            stops = next(answers, False)
            self.send_response(200)
            self.send_header("Content-Length", str(len(CONTENT)))
            self.end_headers()
            try:
                self.wfile.write(CONTENT[:-1])
                if stops:
                    finish.wait(30)
                self.wfile.write(CONTENT[-1:])
            except OSError:
                pass  # The client was killed

    http_server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    http_server.finish = finish
    http_server.url = f"http://127.0.0.1:{http_server.server_port}/passages.tsv"
    threading.Thread(target=http_server.serve_forever, args=(0.01,), daemon=True).start()
    yield http_server
    finish.set()
    http_server.shutdown()
    http_server.server_close()


@pytest.fixture
def unfinished(server, tmp_path):
    """Another process that has downloaded a part of `passages.tsv`, and that part."""
    # tqdm starts a helper process, which shares the lock on the part until it is running.
    # Started before the download, it cannot outlive a kill with that lock.
    code = (
        "import runpy, sys, tqdm; tqdm.tqdm.get_lock(); "
        "runpy.run_path(sys.argv[1])['download_file'](sys.argv[2], sys.argv[3])"
    )
    target = tmp_path / "passages.tsv"
    process = subprocess.Popen([sys.executable, "-c", code, str(SOURCE), server.url, str(target)])
    deadline = time.monotonic() + 30
    while not (parts := [p for p in tmp_path.iterdir() if p.stat().st_size]):
        assert process.poll() is None and time.monotonic() < deadline
        time.sleep(0.01)
    yield process, parts[0]
    process.kill()
    process.wait()


def test_the_part_of_a_killed_download_is_removed(server, unfinished, tmp_path):
    process, part = unfinished
    process.kill()
    process.wait()
    assert part.exists()
    other = tmp_path / "tmp-1-old-passages.tsv.part"
    other.write_bytes(b"part of another file")

    download_file(server.url, str(tmp_path / "passages.tsv"))

    assert sorted(p.name for p in tmp_path.iterdir()) == ["passages.tsv", other.name]
    assert (tmp_path / "passages.tsv").read_bytes() == CONTENT


def test_the_part_of_a_running_download_is_kept(server, unfinished, tmp_path):
    process, part = unfinished

    download_file(server.url, str(tmp_path / "passages.tsv"))

    assert part.exists()
    server.finish.set()
    assert process.wait(30) == 0
    assert [p.name for p in tmp_path.iterdir()] == ["passages.tsv"]
    assert (tmp_path / "passages.tsv").read_bytes() == CONTENT
