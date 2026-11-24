"""Data models for hybrid search."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SearchResult:
    """A single chunk retrieved by hybrid search.

    Attributes:
        chunk_id: Qdrant point id of the chunk.
        chunk_text: Full chunk text (from the stored payload).
        file_path: Source file the chunk came from.
        page_number: 1-based page number within the source file.
        rrf_score: Reciprocal-rank-fusion score; higher is more relevant.
        dense_score: Raw Qdrant score from the dense leg, or ``None``
            when the chunk was not ranked by that leg.
        sparse_score: Raw Qdrant score from the sparse leg, or ``None``
            when the chunk was not ranked by that leg.
        rerank_score: LLM-assigned relevance (0.0–1.0) from the optional
            re-ranker, or ``None`` when re-ranking was not
            applied to this result.
    """

    chunk_id: str
    chunk_text: str
    file_path: str
    page_number: int
    rrf_score: float
    dense_score: float | None = None
    sparse_score: float | None = None
    rerank_score: float | None = None


@dataclass
class SearchResults:
    """Merged, ranked results for a single search query."""

    items: list[SearchResult] = field(default_factory=list)
    query: str = ""

    @property
    def count(self) -> int:
        """Number of results."""
        return len(self.items)

    @property
    def is_empty(self) -> bool:
        """Whether the search produced no results."""
        return not self.items
