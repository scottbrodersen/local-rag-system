"""Unit tests for rag_system.ingest.chunking.html_processor."""

from __future__ import annotations

import codecs
import os
import tempfile

import pytest

from rag_system.ingest.chunking.html_processor import HTMLProcessor
from rag_system.ingest.chunking.models import PageChunk

# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


def _write_temp_html(content: str | bytes) -> str:
    """Write *content* to a temp ``.html`` file; returns its path."""
    if isinstance(content, str):
        content = content.encode("utf-8")
    with tempfile.NamedTemporaryFile(suffix=".html", delete=False) as f:
        f.write(content)
        f.flush()
        return f.name


@pytest.fixture
def basic_html_path():
    """A typical page: headings, a link, an image, a table, plus
    non-content elements (title, body-level script/style)."""
    html = """<!DOCTYPE html>
    <html>
    <head><title>My Page Title</title></head>
    <body>
      <h1>Site Title</h1>
      <h2>Chapter One</h2>
      <h3>Section</h3>
      <p>Body text with a <a href="/link">the link</a> and an
         <img src="pic.png" alt="pic">.</p>
      <table>
        <tr><td>a</td><td>b</td></tr>
        <tr><td>c</td><td>d</td></tr>
      </table>
      <script>var secret_script = 1;</script>
      <style>.secret_style { color: red; }</style>
    </body>
    </html>"""
    path = _write_temp_html(html)
    yield path
    os.unlink(path)


# ------------------------------------------------------------------
# extract_text basics
# ------------------------------------------------------------------


class TestHTMLProcessorExtractText:
    """Tests for HTMLProcessor.extract_text()."""

    def test_returns_exactly_one_page_chunk(self, basic_html_path):
        processor = HTMLProcessor()
        result = processor.extract_text(basic_html_path)
        assert isinstance(result, list)
        assert len(result) == 1
        assert isinstance(result[0], PageChunk)

    def test_page_number_is_one(self, basic_html_path):
        processor = HTMLProcessor()
        result = processor.extract_text(basic_html_path)
        assert result[0].page_number == 1

    def test_source_type_is_html(self, basic_html_path):
        processor = HTMLProcessor()
        result = processor.extract_text(basic_html_path)
        assert result[0].source_type == "html"

    def test_source_root_defaults_to_empty(self, basic_html_path):
        """The processor does not set source_root — the pipeline assigns
        it per set (Task 8); the page must carry the "" default."""
        processor = HTMLProcessor()
        result = processor.extract_text(basic_html_path)
        assert result[0].source_root == ""

    def test_file_path_is_stored(self, basic_html_path):
        processor = HTMLProcessor()
        result = processor.extract_text(basic_html_path)
        assert result[0].file_path == basic_html_path


# ------------------------------------------------------------------
# Markdown conversion
# ------------------------------------------------------------------


class TestMarkdownConversion:
    """markdownify output: ATX headings, links, images, tables."""

    def test_headings_become_atx_lines(self, basic_html_path):
        processor = HTMLProcessor()
        text = processor.extract_text(basic_html_path)[0].text
        assert "# Site Title" in text
        assert "## Chapter One" in text
        assert "### Section" in text

    def test_links_become_markdown_links(self, basic_html_path):
        processor = HTMLProcessor()
        text = processor.extract_text(basic_html_path)[0].text
        assert "[the link](/link)" in text

    def test_images_are_stripped(self, basic_html_path):
        processor = HTMLProcessor()
        text = processor.extract_text(basic_html_path)[0].text
        assert "pic.png" not in text
        assert "![" not in text

    def test_table_becomes_markdown_table(self, basic_html_path):
        processor = HTMLProcessor()
        text = processor.extract_text(basic_html_path)[0].text
        assert "| a | b |" in text
        assert "| c | d |" in text
        assert "| --- | --- |" in text


# ------------------------------------------------------------------
# Config strip (strip_tags / strip_classes)
# ------------------------------------------------------------------


class TestStripTags:
    """strip_tags removes the element and its entire subtree."""

    def test_nav_and_child_links_removed(self):
        html = (
            "<body>"
            "<h1>Main</h1>"
            '<nav><a href="/n1">Nav Link One</a> '
            '<a href="/n2">Nav Link Two</a></nav>'
            "<p>Visible body.</p>"
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor(strip_tags=["nav"]).extract_text(path)
            text = result[0].text
            assert "Nav Link One" not in text
            assert "Nav Link Two" not in text
            assert "/n1" not in text
            assert "Visible body." in text
            assert "Main" in text
        finally:
            os.unlink(path)

    def test_tag_names_case_insensitive(self):
        html = "<body><MAIN>Kept?</MAIN><main>Upper kept</main></body>"
        path = _write_temp_html(html)
        try:
            # lxml lowercases HTML tags, so <MAIN> and <main> both match "main".
            result = HTMLProcessor(strip_tags=["main"]).extract_text(path)
            assert "Kept?" not in result[0].text
            assert "Upper kept" not in result[0].text
        finally:
            os.unlink(path)


class TestStripClasses:
    """strip_classes removes matching elements and their subtrees."""

    def test_classed_element_and_subtree_removed(self):
        html = (
            "<body>"
            "<h1>Main</h1>"
            '<div class="sidebar"><p>Sidebar text</p>'
            '<a href="/side">side link</a></div>'
            "<p>Visible body.</p>"
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor(strip_classes=["sidebar"]).extract_text(path)
            text = result[0].text
            assert "Sidebar text" not in text
            assert "side link" not in text
            assert "Visible body." in text
        finally:
            os.unlink(path)

    def test_class_matching_case_sensitive(self):
        """Class names match as in CSS (case-sensitive): 'AD' must
        survive a strip_classes=['ad'] config."""
        html = (
            "<body>"
            '<div class="ad">lower ad</div>'
            '<div class="AD">upper ad</div>'
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor(strip_classes=["ad"]).extract_text(path)
            text = result[0].text
            assert "lower ad" not in text
            assert "upper ad" in text
        finally:
            os.unlink(path)

    def test_element_with_multiple_classes_matches_any(self):
        html = (
            "<body>"
            '<div class="content ad">combined</div>'
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor(strip_classes=["ad"]).extract_text(path)
            assert "combined" not in result[0].text
        finally:
            os.unlink(path)


# ------------------------------------------------------------------
# Always-strip (head, title, script, style, noscript, template)
# ------------------------------------------------------------------


class TestAlwaysStrip:
    """Non-content elements never reach the Markdown output, even
    outside <head> and regardless of config."""

    @pytest.fixture
    def non_content_html_path(self):
        html = """<html>
        <head><title>PAGE TITLE MARKER</title></head>
        <body>
          <h1>Real Heading</h1>
          <p>Visible text.</p>
          <script>SCRIPT_MARKER</script>
          <style>STYLE_MARKER</style>
          <noscript>NOSCRIPT_MARKER</noscript>
          <template>TEMPLATE_MARKER</template>
        </body>
        </html>"""
        path = _write_temp_html(html)
        yield path
        os.unlink(path)

    def test_non_content_markers_absent(self, non_content_html_path):
        processor = HTMLProcessor()
        text = processor.extract_text(non_content_html_path)[0].text
        for marker in (
            "PAGE TITLE MARKER",
            "SCRIPT_MARKER",
            "STYLE_MARKER",
            "NOSCRIPT_MARKER",
            "TEMPLATE_MARKER",
        ):
            assert marker not in text

    def test_content_survives(self, non_content_html_path):
        processor = HTMLProcessor()
        page = processor.extract_text(non_content_html_path)[0]
        assert "Real Heading" in page.text
        assert "Visible text." in page.text


# ------------------------------------------------------------------
# Heading collection
# ------------------------------------------------------------------


class TestHeadings:
    """h1–h6 collected post-strip, in document order, no de-duplication."""

    def test_document_order_and_flattened_inline_markup(self):
        html = (
            "<body>"
            "<h3>Gamma</h3>"
            "<h1>Alpha</h1>"
            "<h2>Chapter <em>One</em></h2>"
            "<h6>Delta</h6>"
            "<h4></h4>"
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor().extract_text(path)
            # Document order (not heading level); <em> flattens to plain
            # text; the empty h4 is skipped.
            assert result[0].headings == ["Gamma", "Alpha", "Chapter One", "Delta"]
        finally:
            os.unlink(path)

    def test_repeated_headings_not_deduplicated(self):
        html = (
            "<body>"
            "<h2>Results</h2><p>one</p>"
            "<h2>Results</h2><p>two</p>"
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor().extract_text(path)
            assert result[0].headings == ["Results", "Results"]
        finally:
            os.unlink(path)

    def test_headings_inside_stripped_elements_excluded(self):
        html = (
            "<body>"
            "<h1>Main</h1>"
            '<nav><h2>Nav Heading</h2><a href="/n">link</a></nav>'
            "</body>"
        )
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor(strip_tags=["nav"]).extract_text(path)
            assert result[0].headings == ["Main"]
            assert "Nav Heading" not in result[0].text
        finally:
            os.unlink(path)


# ------------------------------------------------------------------
# Errors and edge cases
# ------------------------------------------------------------------


class TestErrorsAndEdgeCases:
    def test_missing_file_raises(self):
        processor = HTMLProcessor()
        with pytest.raises(FileNotFoundError, match="not found"):
            processor.extract_text("/nonexistent/path/file.html")

    def test_missing_file_message_names_path(self):
        processor = HTMLProcessor()
        with pytest.raises(FileNotFoundError) as exc_info:
            processor.extract_text("/no/such/file.html")
        assert "/no/such/file.html" in str(exc_info.value)

    def test_malformed_html_parses_leniently(self):
        """Unclosed <div>/<p> tags do not raise; the recoverable text
        comes through."""
        html = "<div><p>First unclosed paragraph more text</div><p>Second"
        path = _write_temp_html(html)
        try:
            result = HTMLProcessor().extract_text(path)
            assert len(result) == 1
            assert "First unclosed paragraph more text" in result[0].text
            assert "Second" in result[0].text
        finally:
            os.unlink(path)

    def test_empty_file_yields_one_empty_page(self):
        path = _write_temp_html(b"")
        try:
            result = HTMLProcessor().extract_text(path)
            assert len(result) == 1
            assert result[0].text == ""
            assert result[0].headings == []
            assert result[0].source_type == "html"
        finally:
            os.unlink(path)

    def test_whitespace_only_file_yields_one_empty_page(self):
        path = _write_temp_html("   \n\t  \n")
        try:
            result = HTMLProcessor().extract_text(path)
            assert len(result) == 1
            assert result[0].text == ""
            assert result[0].headings == []
        finally:
            os.unlink(path)

    def test_latin1_fallback_decoding(self):
        """'café' encoded in Latin-1 (0xE9) is not valid UTF-8, so the
        fallback must decode it."""
        html = "<html><body><h1>caf\u00e9</h1><p>the caf\u00e9 menu</p></body></html>"
        path = _write_temp_html(html.encode("latin-1"))
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9" in result[0].text
            assert result[0].headings == ["caf\u00e9"]
        finally:
            os.unlink(path)

    def test_utf8_decoding_unchanged(self):
        """Valid UTF-8 takes the primary path (accented text round-trips)."""
        html = "<html><body><p>caf\u00e9 in utf-8</p></body></html>"
        path = _write_temp_html(html)  # helper encodes UTF-8
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9 in utf-8" in result[0].text
        finally:
            os.unlink(path)

    def test_utf16_bom_decoding(self):
        """A BOM-marked UTF-16 file must decode as UTF-16, not fall
        through to Latin-1 (which would yield BOM + null-byte garbage)."""
        html = "<html><body><h1>caf\u00e9</h1><p>h\u00e9llo</p></body></html>"
        path = _write_temp_html(html.encode("utf-16"))  # writes LE BOM
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9" in result[0].text
            assert "h\u00e9llo" in result[0].text
            assert result[0].headings == ["caf\u00e9"]
            assert "\ufeff" not in result[0].text
        finally:
            os.unlink(path)

    def test_utf8_bom_stripped(self):
        """A UTF-8 BOM is consumed (utf-8-sig), not left in the text."""
        html = "<html><body><p>bom content</p></body></html>"
        path = _write_temp_html(b"\xef\xbb\xbf" + html.encode("utf-8"))
        try:
            result = HTMLProcessor().extract_text(path)
            assert result[0].text.strip() == "bom content"
        finally:
            os.unlink(path)

    def test_utf32_le_bom_decodes_as_utf32(self):
        """Regression: the UTF-32 LE BOM (b"\xff\xfe\x00\x00") starts
        with the UTF-16 LE BOM (b"\xff\xfe"); the 4-byte BOMs must be
        checked first, else a UTF-32 LE file is mis-decoded as UTF-16 LE
        (null-byte mojibake)."""
        html = "<html><body><h1>caf\u00e9</h1><p>h\u00e9llo</p></body></html>"
        raw = codecs.BOM_UTF32_LE + html.encode("utf-32-le")
        path = _write_temp_html(raw)
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9" in result[0].text
            assert "h\u00e9llo" in result[0].text
            assert result[0].headings == ["caf\u00e9"]
            assert "\x00" not in result[0].text
        finally:
            os.unlink(path)

    def test_utf32_be_bom_decodes_as_utf32(self):
        """The UTF-32 BE BOM is honoured too (ordering guard: it must not
        be shadowed by the UTF-16 BE BOM either)."""
        html = "<html><body><p>bom content</p></body></html>"
        raw = codecs.BOM_UTF32_BE + html.encode("utf-32-be")
        path = _write_temp_html(raw)
        try:
            result = HTMLProcessor().extract_text(path)
            assert result[0].text.strip() == "bom content"
            assert "\x00" not in result[0].text
        finally:
            os.unlink(path)

    def test_meta_charset_declaration_respected(self):
        """A <meta charset> declaration selects the codec — windows-1252
        smart quotes decode correctly instead of becoming Latin-1 mojibake."""
        html = (
            '<html><head><meta charset="windows-1252"></head>'
            "<body><p>\u201csmart\u201d quotes</p></body></html>"
        )
        path = _write_temp_html(html.encode("cp1252"))
        try:
            result = HTMLProcessor().extract_text(path)
            assert "\u201csmart\u201d quotes" in result[0].text
        finally:
            os.unlink(path)

    def test_earlier_bogus_charset_mention_does_not_win(self):
        """A bare ``charset=`` mention inside a comment or inline script
        before the real declaration must not win: the match is anchored
        to a ``<meta>`` / ``<?xml>`` tag, so this UTF-8 file decodes as
        UTF-8 instead of becoming windows-1252 mojibake."""
        html = (
            "<html><head>"
            "<!-- charset=windows-1252 -->"
            "<script>var enc = 'charset=windows-1252';</script>"
            '<meta charset="utf-8">'
            "</head><body><p>caf\u00e9 stays utf-8</p></body></html>"
        )
        path = _write_temp_html(html)  # helper encodes UTF-8
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9 stays utf-8" in result[0].text
        finally:
            os.unlink(path)

    def test_xml_prolog_encoding_respected(self):
        """An XML-prolog ``encoding=`` declaration is honoured."""
        html = (
            '<?xml version="1.0" encoding="iso-8859-1"?>'
            "<html><body><p>caf\u00e9 via prolog</p></body></html>"
        )
        path = _write_temp_html(html.encode("iso-8859-1"))
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9 via prolog" in result[0].text
        finally:
            os.unlink(path)

    def test_declared_codec_mismatch_falls_back_to_utf8(self):
        """A declaration naming an unknown codec is ignored and UTF-8 wins."""
        html = (
            '<html><head><meta charset="not-a-real-codec"></head>'
            "<body><p>caf\u00e9 still utf-8</p></body></html>"
        )
        path = _write_temp_html(html)  # helper encodes UTF-8
        try:
            result = HTMLProcessor().extract_text(path)
            assert "caf\u00e9 still utf-8" in result[0].text
        finally:
            os.unlink(path)
