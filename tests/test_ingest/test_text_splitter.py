"""Unit tests for rag_system.ingest.chunking.text_splitter."""

from __future__ import annotations

import itertools

import pytest

from rag_system.ingest.chunking.models import Chunk, PageChunk
from rag_system.ingest.chunking.text_splitter import (
    FixedSizeStrategy,
    HeadingAwareStrategy,
    SentenceStrategy,
    SplitterConfig,
    StrategySplit,
    TextSplitter,
    _assemble_chunks,
    _split_by_size,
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

    def test_heading_aware_preserves_content(self, sample_page_with_heading):
        """All original text must be recoverable from chunks."""
        cfg = SplitterConfig(strategy="heading_aware", chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_with_heading)

        # Concatenating chunk texts (without overlap) should cover the original text
        combined = "\n".join(c.text for c in chunks)
        assert "Chapter 1: Introduction" in combined
        assert "Section 1.1 Background" in combined
        assert "Retrieval-Augmented Generation" in combined

    def test_heading_aware_headings_in_chunks(self, sample_page_with_heading):
        """All headings should appear in the combined chunk text."""
        cfg = SplitterConfig(strategy="heading_aware", chunk_size=150, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_with_heading)

        assert len(chunks) >= 2  # Should split into at least 2 chunks

        combined = "\n".join(c.text for c in chunks)
        for heading in sample_page_with_heading.headings:
            idx = combined.find(heading)
            assert idx >= 0, f"Heading '{heading}' not found in chunk text"

    def test_heading_aware_respects_chunk_boundaries(self, sample_page_with_heading):
        """No chunk should exceed chunk_size (or max_chunk_size)."""
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=200, overlap=0, max_chunk_size=300
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_with_heading)

        for c in chunks:
            assert len(c.text) <= cfg.max_chunk_size, (
                f"Chunk text ({len(c.text)}) exceeds max_chunk_size ({cfg.max_chunk_size})"
            )

    def test_sentence_strategy(self, sample_page_no_heading):
        cfg = SplitterConfig(strategy="sentence", chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        assert len(chunks) >= 1
        assert all(isinstance(c, Chunk) for c in chunks)

    def test_sentence_strategy_preserves_content(self, sample_page_no_heading):
        """Sentence strategy should preserve key phrases from input."""
        cfg = SplitterConfig(strategy="sentence", chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        combined = "\n".join(c.text for c in chunks)
        assert "split purely by size" in combined
        assert "sentence boundaries" in combined
        assert "sufficient length" in combined

    def test_fixed_size_strategy_preserves_content(self, sample_page_no_heading):
        """Fixed-size strategy should preserve all input text across chunks."""
        cfg = SplitterConfig(strategy="fixed_size", chunk_size=200, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        combined = "\n".join(c.text for c in chunks)
        assert "split purely by size" in combined
        assert "sentence boundaries" in combined
        assert "sufficient length" in combined

    def test_fixed_size_strategy_respects_chunk_size(self, sample_page_no_heading):
        """No chunk from fixed_size strategy should exceed max_chunk_size."""
        cfg = SplitterConfig(
            strategy="fixed_size", chunk_size=200, overlap=0, max_chunk_size=300
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(sample_page_no_heading)

        for c in chunks:
            assert len(c.text) <= cfg.max_chunk_size

    def test_overlap_between_chunks_preserves_overlap_text(self):
        """Overlap region should appear at the boundary between consecutive chunks."""
        cfg = SplitterConfig(strategy="fixed_size", chunk_size=100, overlap=20)
        splitter = TextSplitter(cfg)
        page1 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="One two three four five six seven eight nine ten. " * 10,
            headings=[],
        )
        page2 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=2,
            text="Eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen twenty. "
            * 5,
            headings=[],
        )
        chunks = splitter.split([page1, page2])

        assert len(chunks) >= 2
        # Overlap is applied in _finalize_chunks between pages
        # Find the boundary chunk (last from page 1) and the next chunk (first from page 2)
        page1_chunks = [c for c in chunks if c.page_number == 1]
        page2_chunks = [c for c in chunks if c.page_number == 2]

        if page1_chunks and page2_chunks:
            prev_chunk_text = page1_chunks[-1].text
            next_chunk_text = page2_chunks[0].text

            # The tail of the previous chunk should appear at the start of the next
            overlap_len = cfg.overlap
            if len(prev_chunk_text) >= overlap_len:
                expected_overlap = prev_chunk_text[-overlap_len:]
                assert next_chunk_text.startswith(expected_overlap), (
                    f"Expected chunk to start with overlap {expected_overlap!r} but got {next_chunk_text[:overlap_len]!r}"
                )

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

        # Verify content from both pages is preserved
        combined = "\n".join(c.text for c in chunks)
        assert "RAG stands for Retrieval-Augmented Generation" in combined
        assert "split purely by size" in combined
        assert "Chapter 1: Introduction" in combined
        assert "without any headings" in combined

    def test_multi_page_content_preservation_order(self):
        """Chunks should appear in page order with correct text content."""
        page1 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="Chapter 1: Introduction\n\nThis is the introduction section. "
            "It contains some basic information about the document. "
            "The document is about RAG systems and how they work.",
            headings=["Chapter 1: Introduction"],
        )
        page2 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=2,
            text="This is a paragraph of text without any headings. "
            "It should be split purely by size or sentence boundaries. "
            "The text continues with more content.",
            headings=[],
        )

        cfg = SplitterConfig(chunk_size=500, overlap=0)
        splitter = TextSplitter(cfg)
        chunks = splitter.split([page1, page2])

        # All chunks from page 1 should come before page 2
        page1_chunks = [c for c in chunks if c.page_number == 1]
        page2_chunks = [c for c in chunks if c.page_number == 2]

        assert len(page1_chunks) >= 1
        assert len(page2_chunks) >= 1
        # Last page 1 chunk index should be less than first page 2 chunk index
        assert page1_chunks[-1].chunk_index < page2_chunks[0].chunk_index

        # Verify content integrity within page groups
        page1_text = "\n".join(c.text for c in page1_chunks)
        page2_text = "\n".join(c.text for c in page2_chunks)

        assert "Chapter 1: Introduction" in page1_text
        assert "Introduction section" in page1_text or "basic information" in page1_text
        assert "without any headings" in page2_text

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


class TestSourceTypePropagation:
    """source_type / source_root propagate from PageChunk to Chunk."""

    @pytest.fixture
    def html_page(self):
        return PageChunk(
            file_path="/abs/site_1/page.html",
            page_number=1,
            text="# Title\n\nSome body text that is long enough to split into "
            "multiple chunks when the chunk size is small.",
            headings=["Title"],
            source_type="html",
            source_root="/abs/site_1",
        )

    @pytest.fixture
    def pdf_page(self):
        return PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="This is a paragraph of text that is long enough to be "
            "split into multiple chunks when the chunk size is small.",
            headings=[],
        )

    def test_defaults(self, pdf_page):
        assert pdf_page.source_type == "pdf"
        assert pdf_page.source_root == ""

    def test_split_propagates_source_fields(self, html_page):
        cfg = SplitterConfig(chunk_size=100, overlap=0)
        chunks = TextSplitter(cfg).split([html_page])

        assert len(chunks) >= 1
        for c in chunks:
            assert c.source_type == "html"
            assert c.source_root == "/abs/site_1"

    def test_split_single_page_propagates_source_fields(self, html_page):
        cfg = SplitterConfig(chunk_size=100, overlap=0)
        chunks = TextSplitter(cfg).split_single_page(html_page)

        assert len(chunks) >= 1
        for c in chunks:
            assert c.source_type == "html"
            assert c.source_root == "/abs/site_1"

    def test_page_without_fields_yields_pdf_defaults(self, pdf_page):
        cfg = SplitterConfig(chunk_size=100, overlap=0)
        chunks = TextSplitter(cfg).split([pdf_page])

        assert len(chunks) >= 1
        for c in chunks:
            assert c.source_type == "pdf"
            assert c.source_root == ""

    def test_split_single_page_defaults(self, pdf_page):
        cfg = SplitterConfig(chunk_size=100, overlap=0)
        chunks = TextSplitter(cfg).split_single_page(pdf_page)

        assert len(chunks) >= 1
        for c in chunks:
            assert c.source_type == "pdf"
            assert c.source_root == ""


class TestHeadingAwareOverlap:
    """heading_aware overlap policy: mid-section boundaries only.

    Overlap is applied **only where a chunk is split in the middle of a
    section** (size-based sub-chunks of an oversized section).  Chunks
    that begin a new section (a heading boundary) are emitted verbatim —
    neither ``_merge_to_chunks`` (within a page) nor
    ``_finalize_chunks`` (across pages) may prepend the previous chunk's
    tail to them.  Where overlap does apply, it must be applied exactly
    once.
    """

    @staticmethod
    def _make_section(n: int, words: int = 40) -> str:
        # Unique tokens per section so overlap tails are unambiguous.
        body = " ".join(f"tok{n}_{i}" for i in range(words))
        return f"Section {n}\n{body}"

    @classmethod
    def _make_page(cls, n_sections: int, words: int = 40) -> PageChunk:
        sections = [cls._make_section(i, words) for i in range(1, n_sections + 1)]
        return PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="\n\n".join(sections),
            headings=[f"Section {i}" for i in range(1, n_sections + 1)],
        )

    def test_section_boundary_chunks_do_not_overlap(self):
        """Chunks that begin a new section must not carry the previous tail."""
        page = self._make_page(3)
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=20, max_chunk_size=500
        )
        # chunk_size=100 < section length (~320) => every section flushes
        # its own chunk, so every boundary is a section (heading) boundary.
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(page)

        assert len(chunks) == 3
        for i, c in enumerate(chunks):
            # Every chunk starts at its heading — no prepended tail.
            assert c.text.startswith(f"Section {i + 1}"), (
                f"Chunk {i} should start at its heading, got {c.text[:40]!r}"
            )
        for prev, cur in itertools.pairwise(chunks):
            assert not cur.text.startswith(prev.text[-cfg.overlap :]), (
                f"Heading-boundary chunk must not overlap, but starts with "
                f"{cur.text[:30]!r}"
            )

    def test_split_does_not_overlap_section_boundaries(self):
        """The pipeline path (split → _finalize_chunks) must not re-apply
        overlap at section boundaries the strategy left clean."""
        page = self._make_page(3)
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=20, max_chunk_size=500
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split([page])

        assert len(chunks) == 3
        for i, c in enumerate(chunks):
            assert c.text.startswith(f"Section {i + 1}"), (
                f"Chunk {i} should start at its heading, got {c.text[:40]!r}"
            )
        for prev, cur in itertools.pairwise(chunks):
            assert not cur.text.startswith(prev.text[-cfg.overlap :]), (
                f"Heading-boundary chunk must not overlap, but starts with "
                f"{cur.text[:30]!r}"
            )

    def test_split_does_not_stack_overlap_on_subchunks(self):
        """Mid-section sub-chunks get overlap exactly once through split()."""
        big_body = " ".join(f"big_{i}" for i in range(300))  # > max_chunk_size
        page = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text=f"Section 1\n{big_body}",
            headings=["Section 1"],
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=20, max_chunk_size=150
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split([page])

        assert len(chunks) >= 3
        assert chunks[0].text.startswith("Section 1")
        for prev, cur in itertools.pairwise(chunks):
            expected = prev.text[-cfg.overlap :]
            assert cur.text.startswith(expected), (
                f"Sub-chunk should start with previous tail {expected!r}"
            )
            # Strip one overlap (+ separator); the next copy of the same
            # tail must NOT follow — that would be a double application.
            remainder = cur.text[len(expected) :].lstrip("\n")
            assert not remainder.startswith(expected), (
                f"Overlap {expected!r} appears twice at the start of the chunk"
            )

    def test_oversized_section_subchunks_share_overlap(self):
        """Size-based sub-chunks of an oversized section join the overlap chain."""
        big_body = " ".join(f"big_{i}" for i in range(300))  # > max_chunk_size
        page = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text=f"Section 1\n{big_body}",
            headings=["Section 1"],
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=20, max_chunk_size=150
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(page)

        assert len(chunks) >= 3
        # The first sub-chunk starts at the heading (no overlap); the rest
        # are mid-section splits and carry the previous sub-chunk's tail.
        assert chunks[0].text.startswith("Section 1")
        for prev, cur in itertools.pairwise(chunks):
            expected = prev.text[-cfg.overlap :]
            assert cur.text.startswith(expected), (
                f"Sub-chunk should start with previous tail {expected!r}, "
                f"but starts with {cur.text[:30]!r}"
            )

    def test_mixed_section_and_subchunk_boundaries(self):
        """Overlap only where the boundary falls mid-section.

        Layout: small section → oversized section (sub-chunks) → small
        section.  Only the sub-chunk boundaries may carry overlap.
        """
        small1 = " ".join(f"a_{i}" for i in range(15))
        big = " ".join(f"big_{i}" for i in range(300))
        small2 = " ".join(f"z_{i}" for i in range(15))
        page = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text=f"Section 1\n{small1}\n\nSection 2\n{big}\n\nSection 3\n{small2}",
            headings=["Section 1", "Section 2", "Section 3"],
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=200, overlap=20, max_chunk_size=250
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split([page])

        # Section 1 alone: it does not fit together with what follows.
        assert chunks[0].text.startswith("Section 1"), f"got {chunks[0].text[:40]!r}"

        # Sub-chunks of Section 2: the first starts at the heading (no
        # overlap with Section 1), the rest carry the previous tail.
        sub = [c for c in chunks if "big_" in c.text]
        assert len(sub) >= 2
        assert sub[0].text.startswith("Section 2"), f"got {sub[0].text[:40]!r}"
        assert not sub[0].text.startswith(chunks[0].text[-cfg.overlap :])
        for prev, cur in itertools.pairwise(sub):
            assert cur.text.startswith(prev.text[-cfg.overlap :]), (
                f"Sub-chunk should start with previous tail, "
                f"but starts with {cur.text[:30]!r}"
            )

        # Section 3: starts at its heading, no overlap with the last sub-chunk.
        last = chunks[-1]
        assert last.text.startswith("Section 3"), f"got {last.text[:40]!r}"
        assert not last.text.startswith(sub[-1].text[-cfg.overlap :])

    def test_cross_page_no_overlap_when_next_page_starts_with_heading(self):
        """_finalize_chunks must not overlap a page whose first chunk
        starts a new section."""
        page1 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="Section 1\n" + " ".join(f"p1_{i}" for i in range(300)),
            headings=["Section 1"],
        )
        page2 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=2,
            text="Section 2\n" + " ".join(f"p2_{i}" for i in range(15)),
            headings=["Section 2"],
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=20, max_chunk_size=150
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split([page1, page2])

        p1 = [c for c in chunks if c.page_number == 1]
        p2 = [c for c in chunks if c.page_number == 2]
        assert p1 and p2

        # Page 1: mid-section sub-chunks still overlap within the page...
        for prev, cur in itertools.pairwise(p1):
            assert cur.text.startswith(prev.text[-cfg.overlap :])
        # ...but page 2's first chunk starts at its heading: no
        # cross-page overlap.
        assert p2[0].text.startswith("Section 2"), f"got {p2[0].text[:40]!r}"
        assert not p2[0].text.startswith(p1[-1].text[-cfg.overlap :])

    def test_cross_page_overlap_when_next_page_continues_section(self):
        """A page that starts mid-section (no heading) still receives the
        cross-page overlap, as before."""
        page1 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text="Section 1\n" + " ".join(f"p1_{i}" for i in range(300)),
            headings=["Section 1"],
        )
        page2 = PageChunk(
            file_path="/test/doc.pdf",
            page_number=2,
            text=" ".join(f"p2_{i}" for i in range(15)),
            headings=[],
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=20, max_chunk_size=150
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split([page1, page2])

        p1 = [c for c in chunks if c.page_number == 1]
        p2 = [c for c in chunks if c.page_number == 2]
        assert p1 and p2
        # Page 2 starts with body text (a continuation) → cross-page
        # overlap is applied.
        expected = p1[-1].text[-cfg.overlap :]
        assert p2[0].text.startswith(expected), (
            f"Continuation chunk should start with previous tail {expected!r}, "
            f"but starts with {p2[0].text[:30]!r}"
        )

    def test_zero_overlap_leaves_chunks_untouched(self):
        """With overlap=0 no chunk may be prefixed with the previous tail."""
        page = self._make_page(3)
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=0, max_chunk_size=500
        )
        splitter = TextSplitter(cfg)
        chunks = splitter.split_single_page(page)

        assert len(chunks) >= 3
        for prev, cur in itertools.pairwise(chunks):
            # Arbitrary non-zero tail; sections use unique tokens, so a match
            # would only be possible if overlap prepending happened.
            assert not cur.text.startswith(prev.text[-30:])


class TestStrategySplit:
    """Tests for the StrategySplit result type."""

    def test_missing_flags_default_to_overlap_allowed(self):
        result = StrategySplit(chunks=["a", "b", "c"])
        assert result.no_overlap == [False, False, False]

    def test_partial_flags_are_padded(self):
        result = StrategySplit(chunks=["a", "b", "c"], no_overlap=[True])
        assert result.no_overlap == [True, False, False]

    def test_excess_flags_are_truncated(self):
        result = StrategySplit(chunks=["a"], no_overlap=[True, False, True])
        assert result.no_overlap == [True]

    def test_empty_split(self):
        result = StrategySplit(chunks=[])
        assert result.no_overlap == []


def _pairs(*headings: str) -> list[tuple[str, str]]:
    """Build ``(heading, normalized_heading)`` pairs, mirroring what
    ``HeadingAwareStrategy.split_text`` precomputes once per call."""
    return [
        (h, HeadingAwareStrategy._normalize_markdown_line(h)) for h in headings if h
    ]


class TestIsHeadingLine:
    """Tests for ``HeadingAwareStrategy._is_heading_line``.

    An *empty* known heading must not match every
    non-blank line because ``str.startswith("")`` is always ``True``.
    """

    def test_blank_line_is_never_a_heading(self):
        assert (
            HeadingAwareStrategy._is_heading_line("", _pairs("Chapter 1")) is False
        )
        assert (
            HeadingAwareStrategy._is_heading_line("   ", _pairs("Chapter 1")) is False
        )

    def test_empty_known_heading_does_not_match_everything(self):
        # An empty pair must not turn every non-blank line into a
        # heading; the method keeps an ``if h`` guard so empty pairs from
        # direct callers are inert too.
        assert (
            HeadingAwareStrategy._is_heading_line(
                "This is ordinary body text.", [("", "")]
            )
            is False
        )
        assert (
            HeadingAwareStrategy._is_heading_line(
                "Another regular line of content.", _pairs("", "Chapter 1")
            )
            is False
        )

    def test_whitespace_only_known_heading_does_not_match(self):
        # ``"   "`` survives the precompute (it is truthy), but a
        # stripped line can never start with leading spaces and its
        # normalized form is empty, so it matches nothing.
        assert (
            HeadingAwareStrategy._is_heading_line("Ordinary line.", _pairs("   "))
            is False
        )

    def test_known_heading_prefix_still_matches(self):
        heading = "A much longer heading text that exceeds forty characters"
        assert len(heading) > 40  # exercise the 40-char prefix path
        assert (
            HeadingAwareStrategy._is_heading_line(
                heading + " and more words", _pairs(heading)
            )
            is True
        )
        assert (
            HeadingAwareStrategy._is_heading_line(
                "Chapter 1: Introduction continues here", _pairs("Chapter 1")
            )
            is True
        )

    def test_marker_patterns_still_match(self):
        assert (
            HeadingAwareStrategy._is_heading_line("1. Introduction to the topic", [])
            is True
        )
        assert (
            HeadingAwareStrategy._is_heading_line("Chapter 2 More on headings", [])
            is True
        )

    def test_ordinary_line_not_a_heading(self):
        assert (
            HeadingAwareStrategy._is_heading_line(
                "Just a plain sentence in the body.", _pairs("Chapter 1")
            )
            is False
        )

    def test_atx_line_matches_known_heading_with_underscores(self):
        # Regression: rule 2 normalized the *line* (dropping ``_``) but
        # compared against the raw known heading, so ``# snake_case part``
        # did not match ``snake_case part`` and the section break was
        # lost.  Both sides must be normalized the same way.
        assert (
            HeadingAwareStrategy._is_heading_line(
                "# snake_case part", _pairs("snake_case part")
            )
            is True
        )
        assert (
            HeadingAwareStrategy._is_heading_line(
                "## multi_word *emphasized* title",
                _pairs("multi_word emphasized title"),
            )
            is True
        )

    def test_atx_heading_text_starting_with_hash_matches(self):
        # Regression: the old normalizer stripped the leading ``#`` run
        # with ``^#{1,6}\s*``, which on the *line* ``# #hashtag`` left
        # ``#hashtag`` while the known heading ``#hashtag`` normalized to
        # ``hashtag`` — the two sides mismatched and the section boundary
        # was lost.  The marker is now stripped only when followed by
        # whitespace, so both sides normalize to ``#hashtag``.
        assert (
            HeadingAwareStrategy._is_heading_line(
                "# #hashtag", _pairs("#hashtag")
            )
            is True
        )

    def test_empty_heading_does_not_fragment_sections(self):
        # Behavioural regression: before the fix, ``headings=[""]`` made
        # every line its own section; now the body stays in one section.
        strat = HeadingAwareStrategy()
        text = (
            "First line of the body.\nSecond line of the body.\nThird line of the body."
        )
        sections = strat._build_sections(
            text, _pairs("", "Chapter 1"), SplitterConfig()
        )
        assert len(sections) == 1
        assert sections[0][1].count("\n") == 2

    def test_hash_heading_starts_its_section(self):
        # Regression: ``# #hashtag`` (an ATX line whose *text* starts
        # with ``#``) must start a new section; with the old normalizer
        # the boundary was lost and the heading stayed body text.
        strat = HeadingAwareStrategy()
        text = "Preamble.\n\n# #hashtag\n\nBody text."
        sections = strat._build_sections(text, _pairs("#hashtag"), SplitterConfig())
        assert sections == [
            ("", "Preamble.\n"),
            ("# #hashtag", "\nBody text."),
        ]


class TestNormalizeMarkdownLine:
    """Tests for ``HeadingAwareStrategy._normalize_markdown_line``."""

    def test_strips_atx_marker(self):
        assert HeadingAwareStrategy._normalize_markdown_line("# Title") == "Title"
        assert (
            HeadingAwareStrategy._normalize_markdown_line("###### Deep Heading")
            == "Deep Heading"
        )

    def test_atx_marker_only_stripped_when_followed_by_whitespace(self):
        """The leading ``#`` run is stripped only when followed by
        whitespace: ``# #hashtag`` normalizes to ``#hashtag`` (the text
        keeps its ``#``) and a literal ``#hashtag`` is left untouched —
        so both sides of a rule-2 comparison normalize identically."""
        assert (
            HeadingAwareStrategy._normalize_markdown_line("# #hashtag") == "#hashtag"
        )
        assert (
            HeadingAwareStrategy._normalize_markdown_line("#hashtag") == "#hashtag"
        )

    def test_rewrites_links_to_text(self):
        assert (
            HeadingAwareStrategy._normalize_markdown_line(
                "## Chapter *One*: [Links](/x)"
            )
            == "Chapter One: Links"
        )

    def test_drops_emphasis_markers(self):
        assert (
            HeadingAwareStrategy._normalize_markdown_line(
                "### Emphasis _here_ and **bold**"
            )
            == "Emphasis here and bold"
        )

    def test_collapses_whitespace(self):
        assert (
            HeadingAwareStrategy._normalize_markdown_line("#   Spaced    Out\t")
            == "Spaced Out"
        )

    def test_non_heading_line_only_rewritten(self):
        # No ATX marker to strip; only link/emphasis rewriting applies.
        assert (
            HeadingAwareStrategy._normalize_markdown_line("See [docs](/d) *now*")
            == "See docs now"
        )


class TestAtxHeadingRecognition:
    """Markdown (ATX) heading recognition for HTML-derived Markdown.

    HTML chunks contain ATX lines (``# Chapter 1``) whose ``#`` prefix
    breaks the plain prefix match, and rendered inline markup (``##
    Chapter *One*: [Links](/x)``) while the processor's known heading is
    the plain text ``Chapter One: Links``.  ATX lines only count when
    they match a processor-provided known heading, so a literal
    ``# comment`` line in PDF body text is not misdetected.
    """

    def test_atx_sections_split_at_boundaries(self):
        """Markdown text with ATX lines and matching known headings splits
        at those boundaries; each emitted chunk begins with the heading line."""
        b1 = " ".join(f"a_{i}" for i in range(30))
        b2 = " ".join(f"b_{i}" for i in range(30))
        page = PageChunk(
            file_path="/abs/site_1/page.html",
            page_number=1,
            text=f"# Introduction\n\n{b1}\n\n## Details\n\n{b2}",
            headings=["Introduction", "Details"],
            source_type="html",
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=0, max_chunk_size=500
        )
        chunks = TextSplitter(cfg).split([page])

        assert len(chunks) == 2, f"expected 2 section chunks, got {len(chunks)}"
        assert chunks[0].text.startswith("# Introduction"), (
            f"Chunk 0 should start at its ATX heading, got {chunks[0].text[:40]!r}"
        )
        assert chunks[1].text.startswith("## Details"), (
            f"Chunk 1 should start at its ATX heading, got {chunks[1].text[:40]!r}"
        )

    def test_atx_heading_with_underscore_splits_section(self):
        """Behavioural regression: an HTML heading whose text contains an
        underscore (``## snake_case part``) must still act as a section
        boundary once both the line and the known heading are normalized."""
        b1 = " ".join(f"x{i}" for i in range(20))
        b2 = " ".join(f"y{i}" for i in range(20))
        page = PageChunk(
            file_path="/abs/site_1/page.html",
            page_number=1,
            text=f"# Introduction\n\n{b1}\n\n## snake_case part\n\n{b2}",
            headings=["Introduction", "snake_case part"],
            source_type="html",
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=0, max_chunk_size=500
        )
        chunks = TextSplitter(cfg).split([page])
        assert len(chunks) == 2, f"expected 2 section chunks, got {len(chunks)}"
        assert chunks[1].text.startswith("## snake_case part"), (
            f"Chunk 1 should start at the underscored heading, "
            f"got {chunks[1].text[:40]!r}"
        )

    def test_unlisted_atx_line_is_not_a_boundary(self):
        """An ATX line with no matching known heading stays body text."""
        assert (
            HeadingAwareStrategy._is_heading_line("# Unlisted Heading", []) is False
        )
        assert (
            HeadingAwareStrategy._is_heading_line(
                "# Title", _pairs("Different")
            )
            is False
        )
        page = PageChunk(
            file_path="/abs/site_1/page.html",
            page_number=1,
            text="Body one.\n\n# Unlisted Heading\n\nBody two.",
            headings=["Other Heading"],
            source_type="html",
        )
        cfg = SplitterConfig(strategy="heading_aware", chunk_size=500, overlap=0)
        chunks = TextSplitter(cfg).split([page])

        # Single section: the ATX line is body text, not a boundary.
        assert len(chunks) == 1, f"expected 1 chunk, got {len(chunks)}"
        assert "# Unlisted Heading" in chunks[0].text

    def test_inline_markup_heading_recognized(self):
        """Known plain-text heading matches the rendered ATX line after
        normalization (emphasis markers + link rewriting)."""
        assert (
            HeadingAwareStrategy._is_heading_line(
                "## Chapter *One*: [Links](/x)", _pairs("Chapter One: Links")
            )
            is True
        )
        b = " ".join(f"c_{i}" for i in range(30))
        page = PageChunk(
            file_path="/abs/site_1/one.html",
            page_number=1,
            text=f"Preamble text.\n\n## Chapter *One*: [Links](/x)\n\n{b}",
            headings=["Chapter One: Links"],
            source_type="html",
        )
        cfg = SplitterConfig(
            strategy="heading_aware", chunk_size=100, overlap=0, max_chunk_size=500
        )
        chunks = TextSplitter(cfg).split([page])

        assert len(chunks) == 2, f"expected 2 chunks, got {len(chunks)}"
        assert chunks[1].text.startswith("## Chapter *One*: [Links](/x)"), (
            f"Chunk 1 should start at the rendered heading, "
            f"got {chunks[1].text[:40]!r}"
        )

    def test_pdf_literal_hash_line_not_a_heading(self):
        """Regression guard for PDFs: a literal ``# comment`` line with no
        matching known heading is body text, not a section boundary."""
        assert HeadingAwareStrategy._is_heading_line("# comment", []) is False
        page = PageChunk(
            file_path="/test/doc.pdf",
            page_number=1,
            text=(
                "Body text before.\n"
                "# comment line from shell output\n"
                "Body text after."
            ),
            headings=[],
        )
        cfg = SplitterConfig(strategy="heading_aware", chunk_size=500, overlap=0)
        chunks = TextSplitter(cfg).split([page])

        # Single chunk: the hash line is body text, PDF behaviour unchanged.
        assert len(chunks) == 1, f"expected 1 chunk, got {len(chunks)}"
        assert "# comment line from shell output" in chunks[0].text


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
        assert result.chunks == []

    def test_sentence_with_no_text(self):
        strat = SentenceStrategy()
        result = strat.split_text("", [], SplitterConfig())
        assert result.chunks == []

    def test_fixed_size_with_no_text(self):
        strat = FixedSizeStrategy()
        result = strat.split_text("", [], SplitterConfig())
        assert result.chunks == []

    def test_heading_aware_respects_max_chunk_size(self, sample_page_long):
        cfg = SplitterConfig(chunk_size=200, max_chunk_size=300, overlap=0)
        strat = HeadingAwareStrategy()
        result = strat.split_text(sample_page_long.text, sample_page_long.headings, cfg)

        for chunk in result.chunks:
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

    def test_split_by_size_preserves_content(self):
        """All input characters (minus leading/trailing whitespace) should appear in chunks."""
        cfg = SplitterConfig(chunk_size=30, overlap=0, max_chunk_size=50)
        text = "hello world this is a test of the splitting logic"
        result = _split_by_size(text, cfg)

        combined = " ".join(result)
        assert "hello world" in combined
        assert "splitting logic" in combined
        assert len(result) >= 2  # Should produce multiple chunks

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

    def test_split_by_size_leading_whitespace(self):
        """Leading whitespace (common in OCR output) should be skipped."""
        cfg = SplitterConfig(chunk_size=50, overlap=0, max_chunk_size=100)
        # Start with leading whitespace — like an OCR artifact
        text = "   \n   some real content here that spans multiple words"
        result = _split_by_size(text, cfg)
        assert len(result) >= 1
        # No chunk should be empty or whitespace-only
        for r in result:
            assert r.strip(), f"Chunk is empty or whitespace-only: {r!r}"
        # All content should be preserved
        assert any("some real content here" in r for r in result)

    def test_split_by_size_whitespace_between_content(self):
        """Whitespace-only regions between content should not slow down splitting."""
        cfg = SplitterConfig(chunk_size=20, overlap=0, max_chunk_size=40)
        # Content separated by a large whitespace gap
        text = "first_chunk" + "   \n" * 50 + "second_chunk"
        result = _split_by_size(text, cfg)
        assert len(result) >= 1
        # No empty or whitespace-only chunks
        for r in result:
            assert r.strip(), f"Chunk is empty or whitespace-only: {r!r}"
        # Both content pieces should be present
        assert "first_chunk" in result
        assert "second_chunk" in result

    def test_assemble_chunks_preserves_content(self):
        """All sentences should appear in the assembled chunks."""
        cfg = SplitterConfig(chunk_size=100, overlap=0, max_chunk_size=150)
        sentences = ["Hello world.", "This is a test.", "Goodbye."]
        result = _assemble_chunks(sentences, cfg)

        combined = " ".join(result)
        assert "Hello world" in combined
        assert "This is a test" in combined
        assert "Goodbye" in combined

    def test_assemble_chunks_respects_max_size(self):
        """No assembled chunk should exceed max_chunk_size."""
        cfg = SplitterConfig(chunk_size=100, overlap=0, max_chunk_size=150)
        sentences = ["Hello world.", "This is a test.", "Goodbye."]
        result = _assemble_chunks(sentences, cfg)
        for r in result:
            assert len(r) <= cfg.max_chunk_size
