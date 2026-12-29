"""Name cached document embeddings after what they were built from.

A folder or file name alone does not identify a corpus: two corpora can share
one, and a corpus can be edited in place. The same corpus can also be embedded
with another checkpoint. Reusing the cache in those cases ranks passages by the
wrong vectors.
"""

import hashlib
import json
from typing import Iterable


def embedding_fingerprint(texts: Iterable[str], **settings) -> str:
    """Return a short hash that changes when any text, the order of the texts, or a setting changes.

    Args:
        texts: The document texts, in the order their embeddings are stored.
        **settings: Whatever else shapes the vectors, such as the checkpoint.

    Returns:
        A 16-character hexadecimal string that is safe to use in a file name.
    """
    digest = hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode("ascii"))
    for text in texts:
        # JSON quotes each text, so moving words between neighbouring texts changes the hash.
        digest.update(json.dumps(text).encode("ascii"))
    return digest.hexdigest()[:16]
