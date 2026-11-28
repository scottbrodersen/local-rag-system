"""Ingestion sub-package — chunk PDFs, embed, and store in Qdrant."""

from __future__ import annotations

from rag_system.ingest.chunking.models import Chunk, PageChunk
from rag_system.ingest.chunking.pdf_processor import PDFProcessor
from rag_system.ingest.chunking.text_splitter import (
    FixedSizeStrategy,
    HeadingAwareStrategy,
    SentenceStrategy,
    SplitterConfig,
    StrategySplit,
    TextSplitter,
)
from rag_system.ingest.embedding.embedder import Embedder, EmbeddingResult
from rag_system.ingest.storage.qdrant_store import QdrantStore

__all__ = [
    "Chunk",
    "Embedder",
    "EmbeddingResult",
    "FixedSizeStrategy",
    "HeadingAwareStrategy",
    "PageChunk",
    "PDFProcessor",
    "QdrantStore",
    "SentenceStrategy",
    "SplitterConfig",
    "StrategySplit",
    "TextSplitter",
]
