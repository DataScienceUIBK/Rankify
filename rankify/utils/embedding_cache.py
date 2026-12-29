"""Name cached document embeddings after what they were built from.

A folder or file name alone does not identify a corpus: two corpora can share
one, and a corpus can be edited in place. Reusing the cache in those cases pairs
the new passages with the old vectors and returns the wrong ones.
"""

import hashlib
import json
from typing import Iterable


def embedding_fingerprint(texts: Iterable[str]) -> str:
    """Return a short hash that changes when any text, or the order of the texts, changes.

    Args:
        texts: The document texts, in the order their embeddings are stored.

    Returns:
        A 16-character hexadecimal string that is safe to use in a file name.
    """
    digest = hashlib.sha256()
    for text in texts:
        # JSON quotes each text, so moving words between neighbouring texts changes the hash.
        digest.update(json.dumps(text).encode("ascii"))
    return digest.hexdigest()[:16]
