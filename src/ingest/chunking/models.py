"""Data models for the chunking pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class PageChunk:
    """Text extracted from a single PDF page."""

    file_path: str
    page_number: int
    text: str
    headings: list[str] = field(default_factory=list)


@dataclass
class Chunk:
    """A final chunk ready for embedding and storage."""

    id: str
    text: str
    file_path: str
    page_number: int
    chunk_index: int
    file_hash: str = ""  # SHA-256 hash of source file for change detection
    dense_vector: list[float] | None = None
    sparse_vector: dict | None = None
