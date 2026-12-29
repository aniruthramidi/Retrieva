"""Sparse lexical vectors for keyword search.

Each token is hashed to a stable index and weighted with a saturated term
frequency, ``(k1 + 1) * tf / (k1 + tf)``. Qdrant scores a query against a chunk
with the dot product of the two sparse vectors. There is no IDF or length
normalization, so this is BM25-style rather than full BM25.
"""

import hashlib
import unicodedata
from collections import Counter

FEATURE_SPACE = 2**20
K1 = 1.2

SparseVector = tuple[list[int], list[float]]


def tokenize(text: str) -> list[str]:
    """Split into lowercase word tokens in any script.

    Letters, numbers and combining marks (vowel signs in Devanagari, Tamil,
    Telugu, ...) stay together; ``_`` and ``-`` join identifier-like tokens
    such as ``policy_2024``. NFKC + casefold makes composed/decomposed and
    differently-cased spellings of the same word hash identically.
    """
    tokens: list[str] = []
    current: list[str] = []

    def flush() -> None:
        token = "".join(current).strip("_-")
        if token and any(unicodedata.category(c)[0] in "LN" for c in token):
            tokens.append(token)
        current.clear()

    for char in unicodedata.normalize("NFKC", text).casefold():
        if unicodedata.category(char)[0] in "LNM" or char in "_-\u200c\u200d":
            current.append(char)
        else:
            flush()
    flush()
    return tokens


def _token_index(token: str) -> int:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, byteorder="big") % FEATURE_SPACE


def encode(text: str) -> SparseVector:
    """Return sorted ``(indices, values)``. Empty if the text has no tokens."""
    weights: dict[int, float] = {}
    for token, frequency in Counter(tokenize(text)).items():
        index = _token_index(token)
        weight = (K1 + 1.0) * frequency / (K1 + frequency)
        weights[index] = weights.get(index, 0.0) + weight

    indices = sorted(weights)
    return indices, [weights[index] for index in indices]
