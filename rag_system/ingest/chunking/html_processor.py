"""HTML text extraction using BeautifulSoup (lxml) and markdownify.

Each HTML file is parsed, stripped of configured elements, and converted
to Markdown.  The result is exposed through the same contract as
:class:`PDFProcessor` — ``extract_text(file_path) -> list[PageChunk]`` —
but every HTML file yields exactly one page (``page_number=1``,
``source_type="html"``).
"""

from __future__ import annotations

import codecs
import os
import re
from collections.abc import Sequence

from bs4 import BeautifulSoup
from markdownify import MarkdownConverter

from rag_system.ingest.chunking.models import PageChunk

# Non-content elements stripped from *every* HTML document, regardless of
# config, before Markdown conversion:
#   - head / title: markdownify emits ``<title>`` as stray plain text, and
#     ``head`` covers meta/link in the common case
#   - script / style / noscript / template: not readable content
# The individual body-level entries catch scripts/styles placed in ``body``
# (the ``head`` entry alone would not).
_ALWAYS_STRIP_TAGS = ("head", "title", "script", "style", "noscript", "template")

# Matches heading tags h1–h6 only (not e.g. a body string "h2").
_HEADING_TAG_RE = re.compile(r"^h[1-6]$")

# BOM → encoding, checked before any other decoding strategy.
# "utf-16"/"utf-32" consume the BOM; "utf-8-sig" strips the UTF-8 BOM.
# The 4-byte BOMs (UTF-32) must be checked before the 2-byte ones
# (UTF-16): BOM_UTF32_LE (b"\xff\xfe\x00\x00") *starts with*
# BOM_UTF16_LE (b"\xff\xfe"), so a UTF-32 LE file would otherwise be
# mis-decoded as UTF-16 LE (null-byte mojibake chunked and embedded as
# if it were real content).  The BE pair is unaffected: BOM_UTF32_BE
# (b"\x00\x00\xfe\xff") does not start with BOM_UTF16_BE (b"\x00\xfe").
_BOM_ENCODINGS = (
    (codecs.BOM_UTF8, "utf-8-sig"),
    (codecs.BOM_UTF32_LE, "utf-32"),
    (codecs.BOM_UTF16_LE, "utf-16"),
    (codecs.BOM_UTF32_BE, "utf-32"),
    (codecs.BOM_UTF16_BE, "utf-16"),
)

# A charset declaration in the document header: an XML prolog
# ``encoding="..."`` or a ``<meta charset=...>`` / http-equiv Content-Type.
# The match is anchored to the tag (``<meta`` / ``<?xml``), so a bare
# ``charset=`` mention inside a comment or inline script cannot win over
# the real declaration.  The header is ASCII, so the pattern is applied
# to the raw bytes directly; the first declaration within the first 4 KiB
# wins.
_CHARSET_RE = re.compile(
    rb"""<\??(?:meta\b[^>]*?\bcharset|xml\b[^>]*?\bencoding)\s*=\s*(?:"([^"]+)"|'([^']+)'|([^\s;>]+))""",
    re.IGNORECASE,
)


class HTMLProcessor:
    """Extract Markdown text and headings from HTML files.

    The conversion pipeline, in order:

    1. Read the file's raw bytes.
    2. Decode: BOM first (UTF-8/16/32), then a charset declared in the
       header (``<meta charset>`` / XML prolog), then UTF-8, falling back
       to Latin-1 on ``UnicodeDecodeError`` (Latin-1 never fails).
    3. Parse leniently with ``lxml`` (malformed markup such as unclosed
       tags is recovered, not an error).
    4. **Always-strip**: decompose every ``head``, ``title``, ``script``,
       ``style``, ``noscript``, ``template`` element.
    5. **Config strip**: decompose elements matching ``strip_tags`` (tag
       names, case-insensitive) and ``strip_classes`` (class names,
       case-sensitive, as in CSS) — including their entire subtrees.
    6. **Headings**: collect the plain text of every surviving ``h1``–``h6``
       in document order.  Empty headings are skipped; repeated headings are
       kept (unlike PDFs there are no running headers, so repeats are real
       structure).
    7. **Convert** to Markdown with markdownify: ``<a href>`` is kept as
       ``[text](href)``, ``<img>`` is stripped, tables become Markdown
       tables, and headings use the ATX style (``# Title``).

    ``source_root`` is **not** set here — the pipeline assigns it per HTML
    set after extraction; the returned page carries the ``""`` default.

    Args:
        strip_tags: Tag names to remove (with their entire subtree) before
            conversion.  Matched case-insensitively — lxml lowercases HTML
            tag names.  Defaults to empty (only the always-strip list
            applies).
        strip_classes: Class names to remove (with their subtree) before
            conversion.  Matched case-sensitively, as in CSS.  Defaults to
            empty.
    """

    def __init__(
        self,
        strip_tags: Sequence[str] = (),
        strip_classes: Sequence[str] = (),
    ) -> None:
        self.strip_tags = tuple(strip_tags)
        self.strip_classes = tuple(strip_classes)

    def extract_text(self, file_path: str) -> list[PageChunk]:
        """Extract Markdown text and headings from an HTML file.

        Args:
            file_path: Path to the HTML (``.html`` / ``.htm``) file.

        Returns:
            A list with exactly one ``PageChunk``: ``page_number=1``,
            ``source_type="html"``, ``text`` the converted Markdown, and
            ``headings`` the surviving h1–h6 texts in document order.  An
            empty (or whitespace-only) source yields one page with empty
            text and no headings — mirroring the empty-PDF behaviour, so
            the splitter then produces no chunks and the pipeline warns.

        Raises:
            FileNotFoundError: If the file does not exist.
        """
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"HTML file not found: {file_path}")

        text = self._read_text(file_path)
        soup = BeautifulSoup(text, "lxml")

        # 1. Always-strip (before anything else).
        self._strip_tags(soup, _ALWAYS_STRIP_TAGS)
        # 2. Config strip (tag names, then class names).
        self._strip_tags(soup, self.strip_tags)
        self._strip_classes(soup, self.strip_classes)

        # 3. Headings, post-strip: headings inside stripped elements are gone.
        headings = self._collect_headings(soup)

        # 4. Convert to ATX Markdown; images are dropped (decision 7).
        markdown = (
            MarkdownConverter(strip=["img"], heading_style="ATX").convert_soup(soup)
            or ""
        )

        return [
            PageChunk(
                file_path=file_path,
                page_number=1,
                text=markdown,
                headings=headings,
                source_type="html",
            )
        ]

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _read_text(file_path: str) -> str:
        """Read the file's bytes and decode them (see ``_decode_html``)."""
        with open(file_path, "rb") as f:
            raw = f.read()
        return HTMLProcessor._decode_html(raw)

    @staticmethod
    def _decode_html(raw: bytes) -> str:
        """Decode HTML bytes: BOM → declared charset → UTF-8 → Latin-1.

        1. A BOM (UTF-8/16/32) is authoritative and decoded as such —
           without this, a UTF-16 file would fall through to Latin-1 and
           yield silent garbage (BOM + null-byte mojibake) that gets
           chunked and embedded as if it were real content.
        2. A charset declared in the header (``<meta charset>`` or an XML
           prolog ``encoding=``) is used when it names a known codec and
           the bytes decode cleanly under it.
        3. Otherwise UTF-8, falling back to Latin-1 on
           ``UnicodeDecodeError`` (Latin-1 maps every byte, so it never
           fails — it is the last resort, not the preference).
        """
        for bom, enc in _BOM_ENCODINGS:
            if raw.startswith(bom):
                return raw.decode(enc)
        match = _CHARSET_RE.search(raw[:4096])
        if match:
            declared = next((g for g in match.groups() if g), b"").decode(
                "ascii", "ignore"
            )
            if declared:
                try:
                    return raw.decode(declared)
                except (LookupError, UnicodeDecodeError):
                    # Unknown codec, or the declaration does not match the
                    # bytes — fall through to UTF-8/Latin-1.
                    pass
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError:
            return raw.decode("latin-1")

    @staticmethod
    def _strip_tags(soup: BeautifulSoup, tag_names: Sequence[str]) -> None:
        """Remove each named tag — and its entire subtree — from *soup*."""
        for tag in tag_names:
            for el in soup.find_all(tag):
                el.decompose()

    @staticmethod
    def _strip_classes(soup: BeautifulSoup, class_names: Sequence[str]) -> None:
        """Remove every element carrying a named class — subtree included."""
        for cls in class_names:
            for el in soup.find_all(class_=cls):
                el.decompose()

    @staticmethod
    def _collect_headings(soup: BeautifulSoup) -> list[str]:
        """Plain text of all h1–h6 elements, document order.

        Inline markup inside a heading (e.g. ``<h2>Chapter <em>One</em>``)
        is flattened to ``Chapter One`` via ``get_text(" ", strip=True)``.
        Empty strings are skipped; duplicates are kept.
        """
        headings: list[str] = []
        for h in soup.find_all(_HEADING_TAG_RE):
            text = h.get_text(" ", strip=True)
            if text:
                headings.append(text)
        return headings
