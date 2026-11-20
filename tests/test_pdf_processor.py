"""Unit tests for src.chunking.pdf_processor."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from src.chunking.models import PageChunk
from src.chunking.pdf_processor import PDFProcessor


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
        """Pass a non-PDF file and expect a ValueError."""
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False, mode="w") as f:
            f.write("this is not a pdf")
            f.flush()
            corrupt_path = f.name
        try:
            processor = PDFProcessor()
            with pytest.raises((ValueError, Exception)):
                processor.extract_text(corrupt_path)
        finally:
            os.unlink(corrupt_path)
