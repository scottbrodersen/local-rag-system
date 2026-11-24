"""Domain-specific exceptions for the search sub-package."""

from __future__ import annotations


class SearchError(Exception):
    """Base class for search failures."""


class EmbeddingError(SearchError):
    """Raised when the query embedding step fails.

    The embedder wraps exhausted API/connection errors (the openai
    ``APIError`` family) in a ``RuntimeError`` after its last retry, or
    returns a result with no dense vector.  This exception re-surfaces
    that failure so callers can distinguish an embedding outage from a
    legitimately empty result set.

    Attributes:
        query: The query text that failed to embed.
        cause: The underlying exception raised by the embedder, or
            ``None`` when the embedder returned a malformed result.
    """

    def __init__(self, query: str, cause: BaseException | None = None) -> None:
        self.query = query
        self.cause = cause
        if cause is not None:
            super().__init__(f"Embedding failed for query {query!r}: {cause}")
        else:
            super().__init__(f"Embedding returned no dense vector for query {query!r}")


class VectorStoreError(SearchError):
    """Raised when a Qdrant search leg (dense or sparse) fails.

    The local Qdrant client raises ``RuntimeError`` when its instance is
    closed or storage cannot be loaded, and ``ValueError`` when the
    collection is missing or a query parameter is invalid.  A failing
    leg is re-raised (rather than silently degrading to an empty result
    set) so callers can distinguish a store outage from a legitimate
    "no matches" answer.

    Attributes:
        leg: Which leg failed — ``"dense"`` or ``"sparse"``.
        cause: The underlying exception raised by the Qdrant client.
    """

    def __init__(self, leg: str, cause: BaseException) -> None:
        self.leg = leg
        self.cause = cause
        super().__init__(f"{leg} search failed: {cause}")
