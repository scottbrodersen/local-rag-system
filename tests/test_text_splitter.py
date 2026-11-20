"""Unit tests for src.chunking.text_splitter."""

from __future__ import annotations

import pytest

from src.chunking.models import Chunk, PageChunk
from src.chunking.text_splitter import (
    FixedSizeStrategy,
    HeadingAwareStrategy,
    SentenceStrategy,
    SplitterConfig,
    TextSplitter,
    _split_by_size,
    _assemble_chunks,
)


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def sample_page_with_heading():
    """A PageChunk with a heading and some text."""
    return PageChunk(
        file_path="/test/doc.pdf",
        page_number=1,
        text="Chapter 1: Introduction\n\nThis is the introduction section. "
        "It contains some basic information about the document. "
        "The document is about RAG systems and how they work.\n\n"
        "Section 1.1 Background\n\n"
        "RAG stands for Retrieval-Augmented Generation. "
        "It combines retrieval and generation to produce better responses.",
        headings=["Chapter 1: Introduction", "Section 1.1 Background"],
    )


@pytest.fixture
def sample_page_no_heading():
    """A PageChunk without headings."""
    return PageChunk(
        file_path="/test/doc.pdf",
        page_number=1,
        text="This is a paragraph of text without any headings. "
        "It should be split purely by size or sentence boundaries. "
        "The text continues with more content to make the chunk larger. "
        "We need enough text to test the splitting logic properly. "
        "More text here to ensure we have sufficient length.",
        headings=[],
    )


@pytest.fixture
def sample_page_long():
    """A PageChunk with text that exceeds max_chunk_size."""
    long_text = "Section 1: Overview\n\n" + "This is a very long paragraph. " * 100
    return PageChunk(
        file_path="/test/doc.pdf",
        page_number=1,
        text=long_text,
        headings=["Section 1: Overview"],
    )


# ------------------------------------------------------------------
# SplitterConfig tests
# ------------------------------------------------------------------


class TestSplitterConfig:
    """Tests for SplitterConfig."""

    def test_default_values(self):
        cfg = SplitterConfig()
        assert cfg.strategy == "heading_aware"
        assert cfg.chunk_size == 500
        assert cfg.overlap == 50
        assert cfg.max_chunk_size == 1000

    def test_custom_values(self):
        cfg = SplitterConfig(chunk_size=256, overlap=25, max_chunk_size=512)
        assert cfg.chunk_size == 256
        assert cfg.overlap == 25
        assert cfg.max_chunk_size == 512


# ------------------------------------------------------------------
# TextSplitter tests
# ------------------------------------------------------------------


class TestTextSplitter:
    """Tests for TextSplitter."""

    def test_heading_aware_strategy(self, sample_page_with_heading):
        cfg = SplitterConfig(strategy="heading_aware", chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_with_heading)

        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)
        # Check that text is present
        assert all(len(c.text) > 0 for c in chunks)

    def test_sentence_strategy(self, sample_page_no_heading):
        cfg = SplitterConfig(strategy="sentence", chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_fixed_size_strategy(self, sample_page_no_heading):
        cfg = SplitterConfig(strategy="fixed_size", chunk_size=200, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        assert len(chunks) >= 1
        for c in chunks:
            assert len(c.text) <= cfg.max_chunk_size

    def test_empty_page(self):
        cfg = SplitterConfig()
        splitter = TextSplitter(cfg)
        page = PageChunk(
            file_path="/test/empty.pdf",
            page_number=1,
            text="",
            headings=[],
        )
        chunks = splitter.split_single_page(page)
        assert len(chunks) == 0

    def test_multiple_pages(self, sample_page_with_heading, sample_page_no_heading):
        cfg = SplitterConfig(chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split([sample_page_with_heading, sample_page_no_heading])

        assert len(chunks) >= 2  # At least one chunk per page
        # Verify chunk IDs are unique
        ids = [c.id for c in chunks]
        assert len(ids) == len(set(ids))
        # Verify chunk_index is sequential
        indices = [c.chunk_index for c in chunks]
        assert indices == list(range(len(indices)))

    def test_invalid_strategy(self):
        cfg = SplitterConfig(strategy="invalid_strategy")
        with pytest.raises(ValueError, match="Unknown strategy"):
            TextSplitter(cfg)

    def test_chunk_has_required_fields(self, sample_page_no_heading):
        cfg = SplitterConfig(chunk_size=200, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        for c in chunks:
            assert c.id is not None
            assert isinstance(c.id, str)
            assert len(c.text) > 0
            assert c.file_path == "/test/doc.pdf"
            assert c.page_number == 1
            assert isinstance(c.chunk_index, int)

    def test_overlap_between_chunks(self):
        cfg = SplitterConfig(strategy="fixed_size", chunk_size=100, overlap=20)
        splitter = TextSplitter(cfg)
        page = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="One two three four five six seven eight nine ten. " * 10,
            headings=[],
        )
        chunks = splitter.split_single_page(page)

        assert len(chunks) >= 2


class TestStrategies:
    """Tests for individual strategy classes."""

    def test_heading_aware_strategy_name(self):
        assert HeadingAwareStrategy().name == "heading_aware"

    def test_sentence_strategy_name(self):
        assert SentenceStrategy().name == "sentence"

    def test_fixed_size_strategy_name(self):
        assert FixedSizeStrategy().name == "fixed_size"

    def test_heading_aware_with_no_text(self):
        strat = HeadingAwareStrategy()
        result = strat.split_text("", ["Heading"], SplitterConfig())
        assert result == []

    def test_sentence_with_no_text(self):
        strat = SentenceStrategy()
        result = strat.split_text("", [], SplitterConfig())
        assert result == []

    def test_fixed_size_with_no_text(self):
        strat = FixedSizeStrategy()
        result = strat.split_text("", [], SplitterConfig())
        assert result == []

    def test_heading_aware_respects_max_chunk_size(self, sample_page_long):
        cfg = SplitterConfig(chunk_size=200, max_chunk_size=300, overlap=0)
        strat = HeadingAwareStrategy()
        result = strat.split_text(sample_page_long.text, sample_page_long.headings, cfg)

        for chunk in result:
            assert len(chunk) <= cfg.max_chunk_size


class TestHelpers:
    """Tests for low-level helper functions."""

    def test_split_by_size_simple(self):
        cfg = SplitterConfig(chunk_size=100, overlap=0, max_chunk_size=150)
        # With spaces for clean breaks
        text = "a " * 125
        result = _split_by_size(text, cfg)
        assert len(result) >= 1
        for r in result:
            assert len(r) <= cfg.max_chunk_size

    def test_split_by_size_no_whitespace(self):
        """When no whitespace exists, falls back to smaller fixed splits."""
        cfg = SplitterConfig(chunk_size=100, overlap=0, max_chunk_size=150)
        text = "a" * 250
        result = _split_by_size(text, cfg)
        assert len(result) >= 1  # may split into more than 2 due to no break points
        for r in result:
            assert len(r) <= cfg.max_chunk_size

    def test_split_by_size_breaks_at_whitespace(self):
        cfg = SplitterConfig(chunk_size=10, overlap=0, max_chunk_size=15)
        text = "hello world foo bar baz"
        result = _split_by_size(text, cfg)
        # Should not end with a space
        for r in result:
            assert not r.endswith(" ")
            assert not r.startswith(" ")

    def test_assemble_chunks(self):
        cfg = SplitterConfig(chunk_size=100, overlap=0, max_chunk_size=150)
        sentences = ["Hello world.", "This is a test.", "Goodbye."]
        result = _assemble_chunks(sentences, cfg)
        assert len(result) >= 1
        for r in result:
            assert len(r) <= cfg.max_chunk_size
