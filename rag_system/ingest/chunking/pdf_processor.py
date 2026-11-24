"""PDF text extraction using pdfplumber."""

from __future__ import annotations

import os
from collections import Counter

import pdfplumber
from pdfplumber.page import Page

from rag_system.ingest.chunking.models import PageChunk


class PDFProcessor:
    """Extract text and headings from PDF files.

    Args:
        heading_size_ratio: A word is a heading *candidate* when its
            font height is at least this multiple of the page's body
            (modal) font height, or when its fontname contains
            ``"Bold"``/``"Black"``.  Defaults to ``1.2`` — catches
            headings that are ~20% larger than the body even when the
            PDF exposes no font metadata (the bold fallback is then
            unavailable).  Raise it (e.g. ``1.5``) for documents with
            low-contrast typography to reduce false positives.

    Raises:
        ValueError: If *heading_size_ratio* is not greater than 1.0.
    """

    def __init__(self, heading_size_ratio: float = 1.2) -> None:
        if heading_size_ratio <= 1.0:
            raise ValueError(
                f"heading_size_ratio must be > 1.0, got {heading_size_ratio}"
            )
        self.heading_size_ratio = heading_size_ratio

    def extract_text(self, file_path: str) -> list[PageChunk]:
        """Extract text and headings from every page of a PDF.

        Args:
            file_path: Path to the PDF file.

        Returns:
            A list of PageChunk objects, one per page.

        Raises:
            FileNotFoundError: If the file does not exist.
            PdfminerException: If the file is not a valid PDF or is
                encrypted.  pdfplumber wraps the underlying pdfminer
                exception — ``PDFSyntaxError`` for malformed files,
                ``PDFPasswordIncorrect`` for encrypted ones — in
                ``pdfplumber.utils.exceptions.PdfminerException``
                (a distinct class; **not** a ``ValueError``).
        """
        if not os.path.isfile(file_path):
            raise FileNotFoundError(f"PDF not found: {file_path}")

        with pdfplumber.open(file_path) as pdf:
            pages: list[PageChunk] = []
            for page_num, page in enumerate(pdf.pages, start=1):
                text = page.extract_text() or ""
                headings = self._extract_headings(page)
                pages.append(
                    PageChunk(
                        file_path=file_path,
                        page_number=page_num,
                        text=text,
                        headings=headings,
                    )
                )

        return pages

    # ------------------------------------------------------------------
    # Heading detection
    # ------------------------------------------------------------------

    def _extract_headings(self, page: Page) -> list[str]:
        """Detect headings using font size, weight, and vertical whitespace.

        The algorithm works in four steps:

        1. **Body text identification** — calculate the mode font height
           across the page to find the body text size.

        2. **Candidate selection** — flag words whose font height is at
           least ``heading_size_ratio`` × the body height *or* that use
           a bold/black typeface (fontname containing "Bold" or
           "Black").

        3. **Line grouping** — group candidate words into lines by their
           y-position (top coordinate).  A gap > 4 px between tops
           indicates a new line.

        4. **Vertical whitespace confirmation** — a true heading usually
           has a larger gap above it than normal line spacing.
           The threshold is ~1× the body height; the first line on a
           page is accepted (it may be a running header or title).

        Purely numeric lines (page numbers) are never treated as
        headings, whatever their size — running page numbers often
        match the heading font size exactly.
        """
        words = page.extract_words()
        if not words:
            return []

        # --- 1. Body text font size (mode of all font heights) --------
        heights = [
            w.get("height", 0)
            for w in words
            if w.get("height", 0) > 0
        ]
        if not heights:
            return []

        height_counts = Counter(heights)
        body_height = height_counts.most_common(1)[0][0]

        # --- 2. Identify candidate heading words ----------------------
        # A word is a candidate if:
        #   • its height >= body_height × heading_size_ratio, OR
        #   • its font name contains "Bold" or "Black" (bold typeface)
        # The 1e-2 tolerance absorbs float error so a word exactly at
        # the ratio (e.g. 12.0 vs 10.0 × 1.2) still qualifies.
        size_threshold = body_height * self.heading_size_ratio - 0.01
        candidate_words = [
            w for w in words
            if w.get("height", 0) >= size_threshold
            or "Bold" in w.get("fontname", "")
            or "Black" in w.get("fontname", "")
        ]
        if not candidate_words:
            return []

        # Sort by y-position (top of page first)
        candidate_words.sort(key=lambda w: w["top"])

        # --- 3. Group into lines by y-position ------------------------
        line_groups: list[tuple[str, float, float]] = []
        current_parts: list[str] = []
        current_top: float | None = None
        current_bottom: float = 0

        for word in candidate_words:
            y_top = word["top"]
            y_bottom = word.get("bottom", y_top + word.get("height", 0))
            text = word["text"].strip()

            if current_top is not None and abs(y_top - current_top) > 4:
                if current_parts:
                    line_groups.append(
                        (" ".join(current_parts), current_top, current_bottom)
                    )
                # New line group: reset the bottom so it is not carried
                # over from earlier groups (a stale max would inflate it
                # and shrink the gap that detects real headings).
                current_parts = []
                current_bottom = y_bottom

            current_parts.append(text)
            current_top = y_top
            current_bottom = max(current_bottom, y_bottom)

        if current_parts:
            line_groups.append(
                (" ".join(current_parts), current_top, current_bottom)
            )

        if not line_groups:
            return []

        # --- 4. Confirm headings via vertical whitespace --------------
        heading_gap_threshold = body_height * 1.0  # gap >= ~1× body height

        seen: set[str] = set()
        headings: list[str] = []

        for i, (heading_text, top_y, _) in enumerate(line_groups):
            # Page numbers: purely numeric lines are never headings.
            if heading_text.isdigit():
                continue
            if heading_text in seen:
                continue
            seen.add(heading_text)

            if i == 0:
                # First line on page — could be a title or running header
                headings.append(heading_text)
            else:
                prev_bottom = line_groups[i - 1][2]
                gap = top_y - prev_bottom
                if gap > heading_gap_threshold:
                    headings.append(heading_text)

        return headings
