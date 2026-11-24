"""Search sub-package — hybrid dense + sparse retrieval."""

from __future__ import annotations

from rag_system.retrieve.search.errors import (
    EmbeddingError,
    SearchError,
    VectorStoreError,
)
from rag_system.retrieve.search.hybrid_search import HybridSearcher
from rag_system.retrieve.search.models import SearchResult, SearchResults
from rag_system.retrieve.search.reranker import LLMReranker

__all__ = [
    "EmbeddingError",
    "HybridSearcher",
    "LLMReranker",
    "SearchError",
    "SearchResult",
    "SearchResults",
    "VectorStoreError",
]
