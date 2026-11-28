"""Chunking sub-package."""

from __future__ import annotations

from rag_system.ingest.chunking.models import Chunk, PageChunk
from rag_system.ingest.chunking.pdf_processor import PDFProcessor
from rag_system.ingest.chunking.text_splitter import (
    Chunk,
    FixedSizeStrategy,
    HeadingAwareStrategy,
    SentenceStrategy,
    SplitterConfig,
    StrategySplit,
    TextSplitter,
)

__all__ = [
    "Chunk",
    "FixedSizeStrategy",
    "HeadingAwareStrategy",
    "PageChunk",
    "PDFProcessor",
    "SentenceStrategy",
    "SplitterConfig",
    "StrategySplit",
    "TextSplitter",
]
