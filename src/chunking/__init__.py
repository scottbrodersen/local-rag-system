"""Chunking sub-package."""

from __future__ import annotations

from src.chunking.models import Chunk, PageChunk
from src.chunking.pdf_processor import PDFProcessor
from src.chunking.text_splitter import (
    Chunk,
    FixedSizeStrategy,
    HeadingAwareStrategy,
    SentenceStrategy,
    SplitterConfig,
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
    "TextSplitter",
]
