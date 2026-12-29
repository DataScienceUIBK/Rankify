"""Download files so that a path only ever holds a complete one.

Datasets, passages and indexes are cached by path: a file that exists is not
downloaded again. A download that breaks off must therefore leave nothing at
that path.
"""

import os

import requests
from tqdm import tqdm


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
    partial = os.path.join(folder, f"tmp-{os.getpid()}-{name}.part")
    try:
        with requests.get(url, stream=True) as response:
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
