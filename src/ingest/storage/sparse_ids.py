"""Stable token → sparse-vector index mapping.

Qdrant sparse (keyword) search matches on the integer *index*, so the
token→index mapping must be **consistent across the whole corpus and
across query vectors**.  We use a deterministic non-cryptographic hash
of the token string, which guarantees the same token always maps to the
same index regardless of document, chunk, or position.

The ingest side (this package) and the retrieval/query side MUST use the
same mapping.  Do not change :func:`token_to_index` without re-ingesting
the entire corpus — existing stored indices would stop matching queries.
"""

from __future__ import annotations

import hashlib

#: Size of the index space produced by :func:`token_to_index` (2**32).
INDEX_SPACE = 2**32


def token_to_index(token: str) -> int:
    """Map a token to a stable, corpus-wide, non-negative sparse index.

    The same token always returns the same index, independent of
    document, chunk, or position.  This is what makes cross-chunk
    sparse (keyword) search work: a query token and a chunk token match
    because they hash to the same index.

    Args:
        token: A single token (e.g. ``"banana"``).

    Returns:
        A non-negative integer in ``[0, 2**32)``.
    """
    return int.from_bytes(
        hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest(), "big"
    )
