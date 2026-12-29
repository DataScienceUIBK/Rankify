"""Download files so that a path only ever holds a complete one.

Datasets, passages and indexes are cached by path: a file that exists is not
downloaded again. A download that breaks off must therefore leave nothing at
that path.
"""

import contextlib
import os
import re

import requests
from tqdm import tqdm

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None


@contextlib.contextmanager
def _in_use(partial: str):
    """Lock `partial`. The system takes the lock back however this process ends."""
    if fcntl is None:  # Windows does not delete a file that is open
        yield
        return
    with open(partial, "ab") as file:
        with contextlib.suppress(OSError):  # Not every file system has locks
            fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _remove_leftovers(folder: str, name: str) -> None:
    """Delete the partial files of downloads of `name` that were killed."""
    partial_name = re.compile(rf"tmp-\d+-{re.escape(name)}\.part")
    for entry in filter(partial_name.fullmatch, os.listdir(folder)):
        leftover = os.path.join(folder, entry)
        with contextlib.suppress(OSError):  # Another process uses it, or was faster
            if os.path.getsize(leftover) == 0:
                continue  # A download that is just starting may not have its lock yet
            if fcntl is not None:
                with open(leftover, "r+b") as file:
                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            os.remove(leftover)


def download_file(url: str, path: str, description: str = None) -> str:
    """Download `url` to `path`, which is created or replaced only once all data has arrived.

    Args:
        url: The address of the file.
        path: Where to store it. Missing folders are created.
        description: Label of the progress bar, the file name by default.

    Returns:
        `path`.

    Raises:
        requests.RequestException: If the server reports an error or the connection breaks.
    """
    folder, name = os.path.split(os.path.abspath(path))
    os.makedirs(folder, exist_ok=True)
    _remove_leftovers(folder, name)
    partial = os.path.join(folder, f"tmp-{os.getpid()}-{name}.part")
    try:
        with _in_use(partial), requests.get(url, stream=True) as response:
            response.raise_for_status()
            total = int(response.headers.get("content-length", 0))
            with open(partial, "wb") as file, tqdm(
                desc=description or f"Downloading {name}",
                total=total or None,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
            ) as bar:
                for chunk in response.iter_content(chunk_size=1024):
                    file.write(chunk)
                    bar.update(len(chunk))
            # urllib3 1.x does not report a connection that closes too early
            received = response.raw.tell()
            if received < total:
                raise requests.ConnectionError(f"{url} sent {received} of {total} bytes")
            os.replace(partial, path)
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    return path
