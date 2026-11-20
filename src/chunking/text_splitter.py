"""Text splitting strategies for the RAG chunking pipeline."""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from typing import ClassVar

from src.chunking.models import Chunk, PageChunk


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SENTENCE_END_RE: re.Pattern[str] = re.compile(
    r"(?<=[.!?])\s+(?=[A-Z\"']|\d)"
)


@dataclass
class SplitterConfig:
    """Parameters that control text splitting."""

    strategy: str = "heading_aware"
    chunk_size: int = 500
    overlap: int = 50
    max_chunk_size: int = 1000

    # --- heading_aware specific ------------------------------------------
    # Minimum amount of text between two consecutive headings to treat
    # the region as a single chunk.  Prevents creating tiny chunks from
    # pages with many headings.
    min_heading_chunk_size: int = 50


# ---------------------------------------------------------------------------
# Strategy base class
# ---------------------------------------------------------------------------


class BaseStrategy:
    """Base interface for a splitting strategy."""

    name: str

    def split_text(self, text: str, headings: list[str], cfg: SplitterConfig) -> list[str]:
        """Split *text* into chunks, optionally guided by *headings*."""
        raise NotImplementedError


# ---------------------------------------------------------------------------
# Heading-aware strategy
# ---------------------------------------------------------------------------


class HeadingAwareStrategy(BaseStrategy):
    """Split text at heading boundaries where possible.

    Algorithm
    ---------
    1. Split the page text into *sections* using the heading positions.
    2. For each section, try to fit it into a single chunk up to
       ``chunk_size``.  If a section is too long, fall back to size-based
       splitting within that section.
    3. When concatenating consecutive sections into one chunk, keep
       ``overlap`` characters of the previous chunk.
    """

    name = "heading_aware"

    # Pattern to detect heading markers in extracted text
    HEADING_MARKERS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"^\s*chapter\s+\d*", re.IGNORECASE),
        re.compile(r"^\s*section\s+\d*", re.IGNORECASE),
        re.compile(r"^\s*\d+\.\s+\w", re.IGNORECASE),
        re.compile(r"^\s*[IVXLC]+\.?\s+\w", re.IGNORECASE),
        re.compile(r"^\s*\d+\.\d+\.\s+\w", re.IGNORECASE),
    ]

    def split_text(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> list[str]:
        if not text.strip():
            return []

        # --- Build section boundaries ----------------------------------
        sections = self._build_sections(text, headings, cfg)

        # --- Merge sections into chunks --------------------------------
        return self._merge_to_chunks(sections, cfg)

    def _build_sections(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> list[tuple[str, str]]:
        """Split text into (heading_label, body) tuples."""
        lines = text.splitlines()
        sections: list[tuple[str, str]] = []
        current_heading: str = ""
        current_lines: list[str] = []

        for line in lines:
            stripped = line.strip()
            if not stripped:
                # Blank line: could end a section
                current_lines.append(line)
                continue

            if self._is_heading_line(stripped, headings):
                # Finalize previous section
                if current_lines:
                    sections.append((current_heading, "\n".join(current_lines)))
                current_heading = stripped
                current_lines = []
            else:
                current_lines.append(line)

        # Finalize last section
        if current_lines:
            sections.append((current_heading, "\n".join(current_lines)))

        return sections

    @staticmethod
    def _is_heading_line(line: str, known_headings: list[str]) -> bool:
        """Check if a line is a heading."""
        stripped = line.strip()
        if not stripped:
            return False
        # Match against known headings from PDFProcessor
        for h in known_headings:
            if stripped.startswith(h[:40]):  # prefix match
                return True
        # Also check regex patterns
        for pat in HeadingAwareStrategy.HEADING_MARKERS:
            if pat.match(stripped):
                return True
        return False

    def _merge_to_chunks(
        self, sections: list[tuple[str, str]], cfg: SplitterConfig
    ) -> list[str]:
        """Merge sections into fixed-size chunks with overlap."""
        chunks: list[str] = []
        buffer: list[str] = []
        buffer_len = 0

        for heading, body in sections:
            # Prepend heading if present
            if heading:
                full_text = f"{heading}\n{body}"
            else:
                full_text = body

            # If this section alone exceeds max_chunk_size, split it
            if len(full_text) > cfg.max_chunk_size:
                # Flush buffer first
                if buffer:
                    chunk_text = "\n".join(buffer)
                    if chunk_text.strip():
                        chunks.append(chunk_text.strip())
                    buffer = []
                    buffer_len = 0

                # Split the large section into size-based chunks
                sub_chunks = _split_by_size(full_text, cfg)
                chunks.extend(sub_chunks)
                continue

            # Try to add to current buffer
            if buffer:
                new_len = buffer_len + len("\n" + full_text)
            else:
                new_len = len(full_text)

            if new_len <= cfg.chunk_size:
                if buffer:
                    buffer.append(full_text)
                    buffer_len = new_len
                else:
                    buffer = [full_text]
                    buffer_len = len(full_text)
            else:
                # Flush buffer as a chunk
                if buffer:
                    chunk_text = "\n".join(buffer).strip()
                    if chunk_text:
                        chunks.append(chunk_text)
                buffer = [full_text]
                buffer_len = len(full_text)

        # Flush remaining
        if buffer:
            chunk_text = "\n".join(buffer).strip()
            if chunk_text:
                chunks.append(chunk_text)

        return chunks


# ---------------------------------------------------------------------------
# Sentence-based strategy
# ---------------------------------------------------------------------------


class SentenceStrategy(BaseStrategy):
    """Split text at sentence boundaries, respecting chunk size."""

    name = "sentence"

    def split_text(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> list[str]:
        if not text.strip():
            return []

        # Prepend heading context if available
        if headings:
            heading_ctx = "; ".join(headings)
            full_text = f"Context: {heading_ctx}.\n\n{text}"
        else:
            full_text = text

        # Split into sentences
        sentences = _split_sentences(full_text)
        return _assemble_chunks(sentences, cfg)


# ---------------------------------------------------------------------------
# Fixed-size strategy
# ---------------------------------------------------------------------------


class FixedSizeStrategy(BaseStrategy):
    """Split text into fixed-size character chunks.

    Attempts to break at whitespace/newlines near the boundary for
    cleaner splits.
    """

    name = "fixed_size"

    def split_text(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> list[str]:
        if not text.strip():
            return []

        if headings:
            full_text = f"Context: {'; '.join(headings)}.\n\n{text}"
        else:
            full_text = text

        return _split_by_size(full_text, cfg)


# ---------------------------------------------------------------------------
# Core TextSplitter
# ---------------------------------------------------------------------------


class TextSplitter:
    """Orchestrates text splitting across multiple pages.

    Parameters
    ----------
    config :
        Splitting parameters.  If ``None``, defaults are used.

    Examples
    --------
    >>> cfg = SplitterConfig(strategy="heading_aware", chunk_size=500, overlap=50)
    >>> splitter = TextSplitter(cfg)
    >>> chunks = splitter.split(pages)  # list[PageChunk] -> list[Chunk]
    """

    # Registry of available strategies
    _STRATEGIES: ClassVar[dict[str, BaseStrategy]] = {
        "heading_aware": HeadingAwareStrategy(),
        "sentence": SentenceStrategy(),
        "fixed_size": FixedSizeStrategy(),
    }

    def __init__(self, config: SplitterConfig | None = None) -> None:
        self.config = config or SplitterConfig()
        strategy = self.config.strategy
        if strategy not in self._STRATEGIES:
            raise ValueError(
                f"Unknown strategy '{strategy}'. "
                f"Available: {list(self._STRATEGIES)}"
            )
        self._strategy = self._STRATEGIES[strategy]

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def split(self, pages: list[PageChunk]) -> list[Chunk]:
        """Split a list of pages into final ``Chunk`` objects.

        Parameters
        ----------
        pages :
            Page chunks from :class:`PDFProcessor.extract_text`.

        Returns
        -------
        list[Chunk]
            Flattened list of chunks with auto-generated IDs.
        """
        all_chunk_texts: list[tuple[str, str, int, str]] = []

        for page in pages:
            page_chunks = self._strategy.split_text(
                page.text, page.headings, self.config
            )
            for chunk_text in page_chunks:
                all_chunk_texts.append(
                    (page.file_path, page.text, page.page_number, chunk_text)
                )

        # Apply overlap and assign IDs
        return self._finalize_chunks(all_chunk_texts)

    def split_single_page(self, page: PageChunk) -> list[Chunk]:
        """Split a single page and return ``Chunk`` objects."""
        texts = self._strategy.split_text(page.text, page.headings, self.config)
        return self._build_chunks(page, texts)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_chunks(
        self, page: PageChunk, texts: list[str]
    ) -> list[Chunk]:
        """Convert raw text lists to ``Chunk`` objects with IDs."""
        chunks: list[Chunk] = []
        for idx, text in enumerate(texts):
            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{page.file_path}/{page.page_number}/{idx}",
                )
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=text,
                    file_path=page.file_path,
                    page_number=page.page_number,
                    chunk_index=idx,
                )
            )
        return chunks

    def _finalize_chunks(
        self, items: list[tuple[str, str, int, str]]
    ) -> list[Chunk]:
        """Build final ``Chunk`` list with overlap applied between pages."""
        cfg = self.config
        chunks: list[Chunk] = []
        global_index = 0

        for file_path, full_page_text, page_number, chunk_text in items:
            # Apply overlap: prepend tail of previous chunk
            if chunks and cfg.overlap > 0 and chunks[-1].text:
                overlap_text = self._get_overlap(chunks[-1].text, cfg.overlap)
                if overlap_text and not chunk_text.startswith(overlap_text):
                    chunk_text = overlap_text + "\n" + chunk_text

            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{file_path}/{page_number}/{global_index}",
                )
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    file_path=file_path,
                    page_number=page_number,
                    chunk_index=global_index,
                )
            )
            global_index += 1

        return chunks

    @staticmethod
    def _get_overlap(text: str, max_len: int) -> str:
        """Get the tail of *text* up to *max_len* characters."""
        if len(text) <= max_len:
            return text
        return text[-max_len:]


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def _split_sentences(text: str) -> list[str]:
    """Split *text* into sentences, keeping delimiters."""
    parts = _SENTENCE_END_RE.split(text)
    result: list[str] = []
    for part in parts:
        s = part.strip()
        if s:
            result.append(s)

    if not result:
        # Fallback: simple newline split
        return [p.strip() for p in text.splitlines() if p.strip()]

    return result


def _assemble_chunks(sentences: list[str], cfg: SplitterConfig) -> list[str]:
    """Assemble sentences into fixed-size chunks."""
    if not sentences:
        return []

    chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for sentence in sentences:
        s = sentence.strip()
        if not s:
            continue

        # Check if adding this sentence exceeds max_chunk_size
        sep = " " if current else ""
        new_len = current_len + len(sep + s)

        if new_len > cfg.max_chunk_size and current:
            # Flush current chunk
            chunks.append(" ".join(current))
            # Start new chunk with overlap sentences
            overlap_count = max(1, len(current) // 2)
            current = current[-overlap_count:]
            current_len = sum(len(c) + 1 for c in current)
            # Re-add this sentence
            if current_len + len(s) <= cfg.chunk_size:
                current.append(s)
                current_len += len(s)
            else:
                if current:
                    chunks.append(" ".join(current))
                current = [s]
                current_len = len(s)
        else:
            current.append(s)
            current_len = new_len

    if current:
        chunks.append(" ".join(current))

    return chunks


def _split_by_size(text: str, cfg: SplitterConfig) -> list[str]:
    """Split *text* into fixed-size chunks, breaking at whitespace."""
    if not text.strip():
        return []

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        # Calculate end position
        end = start + cfg.chunk_size

        # Don't exceed max_chunk_size
        if end - start > cfg.max_chunk_size:
            end = start + cfg.max_chunk_size

        # Check if we've reached the end
        if end >= text_len:
            remaining = text[start:].strip()
            if remaining:
                chunks.append(remaining)
            break

        # Try to break at whitespace near the end position
        # Look back up to 50 chars for a clean break point
        break_pos = end
        search_start = max(start + cfg.chunk_size - 50, start)

        # First try newline
        last_newline = text.rfind("\n", search_start, end)
        if last_newline > start:
            break_pos = last_newline + 1
        else:
            # Then try space
            last_space = text.rfind(" ", search_start, end)
            if last_space > start:
                break_pos = last_space + 1

        chunk = text[start:break_pos].strip()
        if chunk:
            chunks.append(chunk)

        start = break_pos

    return chunks
