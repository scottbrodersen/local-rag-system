"""Unit tests for rag_system.ingest.chunking.pdf_processor."""

from __future__ import annotations

import os
import tempfile

import pytest

from rag_system.ingest.chunking.models import PageChunk
from rag_system.ingest.chunking.pdf_processor import PDFProcessor

# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture
def sample_pdf_path():
    """Create a minimal PDF with text and headings for testing.

    We build a tiny PDF using raw PDF syntax so we don't need extra
    test dependencies.  The PDF has one page with a heading and a
    paragraph.
    """
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n"
        b"endobj\n"
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
        b"endobj\n"
        b"4 0 obj\n"
        b"<< /Length 98 >>\n"
        b"stream\n"
        b"BT\n/F1 16 Tf 50 700 Td (Chapter 1: Introduction) Tj\n"
        b"/F1 12 Tf 50 670 Td (This is a test paragraph.) Tj\n"
        b"ET\n"
        b"endstream\n"
        b"endobj\n"
        b"5 0 obj\n"
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
        b"endobj\n"
        b"xref\n"
        b"0 6\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000280 00000 n \n"
        b"0000000430 00000 n \n"
        b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
        b"startxref\n508\n%%EOF\n"
    )
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_content)
        f.flush()
        yield f.name
    os.unlink(f.name)


@pytest.fixture
def empty_pdf_path():
    """Create a minimal valid PDF with no content."""
    pdf_content = (
        b"%PDF-1.4\n"
        b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
        b"2 0 obj\n"
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n"
        b"endobj\n"
        b"3 0 obj\n"
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Contents 4 0 R >>\n"
        b"endobj\n"
        b"4 0 obj\n"
        b"<< /Length 0 >>\n"
        b"stream\nendstream\n"
        b"endobj\n"
        b"xref\n"
        b"0 5\n"
        b"0000000000 65535 f \n"
        b"0000000009 00000 n \n"
        b"0000000058 00000 n \n"
        b"0000000115 00000 n \n"
        b"0000000254 00000 n \n"
        b"trailer\n<< /Size 5 /Root 1 0 R >>\n"
        b"startxref\n296\n%%EOF\n"
    )
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
        f.write(pdf_content)
        f.flush()
        yield f.name
    os.unlink(f.name)


# ------------------------------------------------------------------
# Tests
# ------------------------------------------------------------------


class TestPDFProcessorExtractText:
    """Tests for PDFProcessor.extract_text()."""

    def test_returns_list_of_page_chunks(self, sample_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(sample_pdf_path)
        assert isinstance(result, list)
        assert all(isinstance(p, PageChunk) for p in result)

    def test_one_page_for_single_page_pdf(self, sample_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(sample_pdf_path)
        assert len(result) == 1

    def test_page_number_is_correct(self, sample_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(sample_pdf_path)
        assert result[0].page_number == 1

    def test_file_path_is_stored(self, sample_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(sample_pdf_path)
        assert result[0].file_path == sample_pdf_path

    def test_text_is_extracted(self, sample_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(sample_pdf_path)
        assert len(result[0].text) > 0

    def test_heading_detected(self, sample_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(sample_pdf_path)
        # We expect "Chapter 1: Introduction" to be detected
        assert any("Introduction" in h for h in result[0].headings)

    def test_empty_pdf_returns_page_with_empty_text(self, empty_pdf_path):
        processor = PDFProcessor()
        result = processor.extract_text(empty_pdf_path)
        assert len(result) == 1
        assert result[0].text == ""
        assert result[0].headings == []

    def test_file_not_found_raises(self):
        processor = PDFProcessor()
        with pytest.raises(FileNotFoundError, match="not found"):
            processor.extract_text("/nonexistent/path/file.pdf")

    def test_corrupt_file_raises(self):
        """A non-PDF file raises pdfplumber's PdfminerException.

        Verified against the installed pdfplumber/pdfminer.six: a malformed
        file raises ``pdfplumber.utils.exceptions.PdfminerException``
        wrapping pdfminer's ``PDFSyntaxError``.  Neither is a
        ``ValueError``.
        """
        from pdfminer.pdfexceptions import PDFException
        from pdfplumber.utils.exceptions import PdfminerException

        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False, mode="w") as f:
            f.write("this is not a pdf")
            f.flush()
            corrupt_path = f.name
        try:
            processor = PDFProcessor()
            with pytest.raises(PdfminerException) as exc_info:
                processor.extract_text(corrupt_path)
            # The underlying pdfminer error (PDFSyntaxError here) is wrapped.
            assert isinstance(exc_info.value.args[0], PDFException)
        finally:
            os.unlink(corrupt_path)


# ------------------------------------------------------------------
# _extract_headings line-grouping tests
# ------------------------------------------------------------------


class _FakePage:
    """Minimal ``pdfplumber.Page`` stand-in.

    ``_extract_headings`` only uses ``page.extract_words()``, so a real
    page (with exact per-word boxes) is not needed.
    """

    def __init__(self, words: list[dict]) -> None:
        self._words = words

    def extract_words(self) -> list[dict]:
        return self._words


def _word(text, top, height, bottom, fontname="Helvetica"):
    """Build a pdfplumber-style word dict."""
    return {
        "text": text,
        "top": top,
        "height": height,
        "bottom": bottom,
        "fontname": fontname,
    }


class TestExtractHeadingsGrouping:
    """Tests for the line-grouping step of PDFProcessor._extract_headings."""

    def test_bottom_not_carried_over_between_line_groups(self):
        """``current_bottom`` must reset per line group.

        Layout (y increases downward):

        * ``Title``  — tall bold word, box extends far down (bottom 195).
        * ``Small``  — small bold line whose true bottom (115) is *above*
          the title's bottom, i.e. inside the title's box.
        * ``HeadingC`` — real heading: the gap above it measured from
          ``Small``'s true bottom is 200 - 115 = 85, far above the
          threshold (body height 10).
        """
        words = [
            _word(
                "Title", top=100.0, height=95.0, bottom=195.0, fontname="Helvetica-Bold"
            ),
            _word(
                "Small", top=110.0, height=5.0, bottom=115.0, fontname="Helvetica-Bold"
            ),
            _word(
                "HeadingC",
                top=200.0,
                height=8.0,
                bottom=208.0,
                fontname="Helvetica-Bold",
            ),
        ]
        # Body words (non-candidates) make 10 the modal height, so the
        # heading-gap threshold is 10.0.
        words += [
            _word(f"w{i}", top=250.0 + i, height=10.0, bottom=260.0 + i)
            for i in range(8)
        ]

        headings = PDFProcessor()._extract_headings(_FakePage(words))

        # ``Small`` is correctly suppressed (negative gap vs the title),
        # but ``HeadingC`` has a real 85px gap above it.
        assert headings == ["Title", "HeadingC"]

    def test_group_bottom_uses_max_of_own_words(self):
        """The fix keeps the per-group ``max()`` (not just the first
        word's bottom), so a tall word later in the same line still
        extends the group's bottom.

        Line 1: short word (bottom 105) followed, in the same line, by a
        tall word (bottom 250).  Line 2 sits 10px below the tall word's
        bottom — a gap of exactly 10 is *not* > 10, so it must not be
        detected as a heading.  An over-corrected fix that reset the
        bottom to the first word only (105) would see a 155px gap and
        wrongly detect line 2.
        """
        words = [
            _word("S", top=100.0, height=5.0, bottom=105.0, fontname="Helvetica-Bold"),
            _word(
                "T", top=101.0, height=149.0, bottom=250.0, fontname="Helvetica-Bold"
            ),
            _word("H", top=260.0, height=10.0, bottom=270.0, fontname="Helvetica-Bold"),
        ]
        words += [
            _word(f"w{i}", top=400.0 + i, height=10.0, bottom=410.0 + i)
            for i in range(8)
        ]

        headings = PDFProcessor()._extract_headings(_FakePage(words))

        assert headings == ["S T"]


class TestHeadingSizeRatio:
    """heading_size_ratio controls the size-based candidate threshold.

    The fake pages expose no bold fontname (fontname "Helvetica"), so
    the size rule is the only candidate path — mirroring real-world
    PDFs whose font metadata is empty.
    """

    @staticmethod
    def _page(heading_height: float, body_height: float = 10.0) -> _FakePage:
        words = [
            _word(
                "Heading",
                top=100.0,
                height=heading_height,
                bottom=100.0 + heading_height,
            )
        ]
        # Enough body words to make body_height the modal height.
        words += [
            _word(
                f"w{i}",
                top=200.0 + i * 12,
                height=body_height,
                bottom=200.0 + i * 12 + body_height,
            )
            for i in range(8)
        ]
        return _FakePage(words)

    def test_default_ratio_catches_modest_contrast(self):
        """13pt headings on a 10pt body (1.3×) — the case the old
        fixed +4pt threshold missed."""
        headings = PDFProcessor()._extract_headings(self._page(13.0))
        assert headings == ["Heading"]

    def test_higher_ratio_suppresses_modest_contrast(self):
        """At 1.5× the same 13pt line is no longer a candidate."""
        headings = PDFProcessor(heading_size_ratio=1.5)._extract_headings(self._page(13.0))
        assert headings == []

    def test_word_exactly_at_ratio_qualifies(self):
        """Float tolerance: 12.0 vs 10.0 × 1.2 must not fail on float error."""
        headings = PDFProcessor()._extract_headings(self._page(12.0))
        assert headings == ["Heading"]

    def test_invalid_ratio_raises(self):
        with pytest.raises(ValueError, match="heading_size_ratio"):
            PDFProcessor(heading_size_ratio=1.0)
        with pytest.raises(ValueError, match="heading_size_ratio"):
            PDFProcessor(heading_size_ratio=0.5)

    def test_purely_numeric_lines_are_not_headings(self):
        """Running page numbers often match the heading font size;
        a purely numeric line must never be detected as a heading."""
        words = [
            _word("42", top=100.0, height=13.0, bottom=113.0),
            _word("Title", top=150.0, height=13.0, bottom=163.0),
        ]
        words += [
            _word(f"w{i}", top=200.0 + i * 12, height=10.0, bottom=210.0 + i * 12)
            for i in range(8)
        ]
        headings = PDFProcessor()._extract_headings(_FakePage(words))
        assert headings == ["Title"]

    def test_numbered_heading_with_period_is_kept(self):
        """'4.' is not purely numeric — numbered headings stay."""
        words = [
            _word("4.", top=100.0, height=13.0, bottom=113.0),
        ]
        words += [
            _word(f"w{i}", top=200.0 + i * 12, height=10.0, bottom=210.0 + i * 12)
            for i in range(8)
        ]
        headings = PDFProcessor()._extract_headings(_FakePage(words))
        assert headings == ["4."]
