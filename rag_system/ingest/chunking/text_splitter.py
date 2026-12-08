"""Text splitting strategies for the RAG chunking pipeline."""

from __future__ import annotations

import hashlib
import re
import uuid
from dataclasses import dataclass, field
from typing import ClassVar

from rag_system.ingest.chunking.models import Chunk, PageChunk

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

_SENTENCE_END_RE: re.Pattern[str] = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"']|\d)")

# ATX Markdown heading: ``# Title`` … ``###### Title`` (requires the
# space after the marker run, so ``#comment`` is not a heading).
_ATX_HEADING_RE: re.Pattern[str] = re.compile(r"^(#{1,6})\s+(.+)$")


@dataclass
class SplitterConfig:
    """Parameters that control text splitting."""

    strategy: str = "heading_aware"
    chunk_size: int = 500
    overlap: int = 50
    max_chunk_size: int = 1000


# ---------------------------------------------------------------------------
# Strategy base class
# ---------------------------------------------------------------------------


@dataclass
class StrategySplit:
    """Result of :meth:`BaseStrategy.split_text`.

    Attributes
    ----------
    chunks:
        Ordered chunk texts.
    no_overlap:
        Per-chunk flags parallel to ``chunks``.  ``True`` where the
        chunk begins a new section (a heading boundary) and must not
        receive overlap from the previous chunk; ``False`` where the
        chunk continues the previous chunk (a mid-section split) and
        overlap applies.  Strategies without section structure may omit
        the flags — missing entries default to ``False`` (overlap
        allowed).
    """

    chunks: list[str]
    no_overlap: list[bool] = field(default_factory=list)

    def __post_init__(self) -> None:
        # Keep the flags parallel to the chunks so consumers can index
        # them safely; missing entries mean "overlap allowed".
        n = len(self.chunks)
        if len(self.no_overlap) < n:
            self.no_overlap = [*self.no_overlap, *[False] * (n - len(self.no_overlap))]
        elif len(self.no_overlap) > n:
            self.no_overlap = self.no_overlap[:n]


class BaseStrategy:
    """Base interface for a splitting strategy."""

    name: str

    def split_text(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> StrategySplit:
        """Split *text* into chunks, optionally guided by *headings*.

        Returns a :class:`StrategySplit`; strategies that track section
        structure mark section-starting chunks with ``no_overlap`` so
        the caller can skip overlap at heading boundaries.
        """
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
    3. Overlap is applied **only at mid-section boundaries**: when a
       section is size-split, each sub-chunk after the first is
       prepended with up to ``overlap`` characters from the previous
       sub-chunk's tail.  Chunks that begin a new section (the boundary
       is a heading) are emitted verbatim — a heading never carries
       dead text from the previous section.  The per-chunk ``no_overlap``
       flags are surfaced to ``TextSplitter._finalize_chunks`` so the
       cross-page pass honours the same policy.
    """

    name = "heading_aware"

    # Pattern to detect heading markers in extracted text
    # These patterns anchor to the start of a line and look for specific
    # heading prefixes — no length cap needed since they require structured
    # markers (keywords, numbers, Roman numerals), not arbitrary text.
    HEADING_MARKERS: ClassVar[list[re.Pattern[str]]] = [
        re.compile(r"^\s*chapter\s+\d*", re.IGNORECASE),
        re.compile(r"^\s*section\s+\d*", re.IGNORECASE),
        re.compile(r"^\s*appendix\s+[A-Z0-9]*", re.IGNORECASE),
        re.compile(r"^\s*part\s+[A-Z0-9]*", re.IGNORECASE),
        re.compile(r"^\s*\d+\.\s+\w", re.IGNORECASE),
        re.compile(r"^\s*[IVXLC]+\.?\s+\w", re.IGNORECASE),
        re.compile(r"^\s*\d+\.\d+\.\s+\w", re.IGNORECASE),
    ]

    def split_text(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> StrategySplit:
        if not text.strip():
            return StrategySplit(chunks=[])

        # Known headings normalized once per call: rule 2 compares every
        # ATX line against them, so normalizing per line would cost
        # O(lines x headings) regex passes on large pages.
        normalized_headings = [
            (h, self._normalize_markdown_line(h)) for h in headings if h
        ]

        # --- Build section boundaries ----------------------------------
        sections = self._build_sections(text, normalized_headings, cfg)

        # --- Merge sections into chunks --------------------------------
        return self._merge_to_chunks(sections, cfg)

    def _build_sections(
        self,
        text: str,
        normalized_headings: list[tuple[str, str]],
        cfg: SplitterConfig,
    ) -> list[tuple[str, str]]:
        """Split text into (heading_label, body) tuples.

        ``normalized_headings`` are the page's known headings as
        ``(heading, normalized_heading)`` pairs, precomputed once per
        ``split_text`` call (see there); heading detection compares
        against them without re-normalizing per line.
        """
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

            if self._is_heading_line(stripped, normalized_headings):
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
    def _normalize_markdown_line(s: str) -> str:
        """Normalize a Markdown line for comparison against plain-text headings.

        Strips a leading ``#{1,6}`` ATX marker run **only when followed
        by whitespace** (the ATX form — a literal ``#hashtag`` keeps its
        ``#``), rewrites ``[text](url)`` links to ``text``, drops ``*``
        and ``_`` emphasis markers, and collapses whitespace — so a
        rendered ATX heading such as ``## Chapter *One*: [Links](/x)``
        compares as ``Chapter One: Links``, matching the processor's
        plain-text known heading (``get_text(" ", strip=True)`` on the
        h1–h6 element), and ``# #hashtag`` compares as ``#hashtag``,
        matching the known heading ``#hashtag``.
        """
        line = re.sub(r"^#{1,6}(?=\s)", "", s)
        line = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", line)
        line = line.replace("*", "").replace("_", "")
        return " ".join(line.split())

    @staticmethod
    def _is_heading_line(
        line: str,
        known_headings: list[tuple[str, str]],
    ) -> bool:
        """Check if a line is a heading.

        Three rules, in order:

        1. The line prefix-matches a processor-provided known heading
           (``h[:40]`` prefix).
        2. The line is an ATX Markdown heading (``# `` … ``###### ``) and
           its normalized remainder prefix-matches a known heading that has
           been normalized the *same way* (both sides lose emphasis
           markers, so ``# snake_case part`` matches the known heading
           ``snake_case part``).  ATX lines only count when a known
           heading matches: a literal ``# comment`` line in PDF body text
           (shell prompts, embedded Markdown) is not misdetected, while
           every HTML h1–h6 line (the processor lists them all in
           ``known_headings``) is.
        3. The line matches one of the ``HEADING_MARKERS`` regexes — the
           pre-HTML fallback for PDF body text.

        ``known_headings`` are ``(heading, normalized_heading)`` pairs
        precomputed once per ``split_text`` call by the caller, so rule 2
        never re-normalizes a known heading per line.
        """
        stripped = line.strip()
        if not stripped:
            return False
        # Match against known headings from PDFProcessor
        for h, _ in known_headings:
            if h and stripped.startswith(h[:40]):  # prefix match
                return True
        # ATX Markdown heading (from HTML documents): counts only when the
        # normalized remainder matches a known heading normalized the same
        # way — the line loses its emphasis markers, so the known heading
        # must too (else "# snake_case part" would not match "snake_case
        # part").
        if _ATX_HEADING_RE.match(stripped):
            normalized = HeadingAwareStrategy._normalize_markdown_line(stripped)
            for h, normalized_h in known_headings:
                if normalized_h and normalized.startswith(normalized_h[:40]):
                    return True
        # Regex markers: the pre-HTML fallback for PDF body text
        for pat in HeadingAwareStrategy.HEADING_MARKERS:
            if pat.match(stripped):
                return True
        return False

    def _merge_to_chunks(
        self, sections: list[tuple[str, str]], cfg: SplitterConfig
    ) -> StrategySplit:
        """Merge sections into fixed-size chunks.

        Overlap is applied only at mid-section boundaries: sub-chunks
        produced by size-splitting an oversized section repeat the tail
        of the previous sub-chunk (up to ``cfg.overlap`` characters, via
        :meth:`TextSplitter._get_overlap` — the same helper used by
        ``_finalize_chunks`` — so the cross-page pass recognises chunks
        that already carry the overlap and does not apply it twice).
        Chunks that begin a new section are emitted verbatim, and the
        returned :class:`StrategySplit` carries a ``no_overlap`` flag
        per chunk so ``_finalize_chunks`` honours the same policy
        across pages.
        """
        chunks: list[str] = []
        no_overlap: list[bool] = []
        buffer: list[tuple[str, str]] = []  # (heading, full_text)
        buffer_len = 0

        def emit(chunk_text: str, *, starts_section: bool) -> None:
            """Append a chunk.

            The tail of the previously emitted chunk (up to
            ``cfg.overlap`` characters) is prepended only when the
            chunk continues the previous chunk mid-section.  Chunks
            that begin a new section are emitted verbatim.
            """
            chunk_text = chunk_text.strip()
            if not chunk_text:
                return
            if not starts_section and chunks and cfg.overlap > 0:
                overlap_text = TextSplitter._get_overlap(chunks[-1], cfg.overlap)
                if overlap_text and not chunk_text.startswith(overlap_text):
                    chunk_text = overlap_text + "\n" + chunk_text
            chunks.append(chunk_text)
            no_overlap.append(starts_section)

        def flush_buffer() -> None:
            """Flush the accumulated sections as one chunk.

            The chunk starts where its first section starts: a new
            section (no overlap) when that section carries a heading,
            or a mid-section continuation (overlap allowed) when it is
            the page's heading-less preamble.
            """
            nonlocal buffer, buffer_len
            if buffer:
                emit(
                    "\n".join(full for _, full in buffer),
                    starts_section=bool(buffer[0][0]),
                )
                buffer = []
                buffer_len = 0

        for heading, body in sections:
            # Prepend heading if present
            if heading:
                full_text = f"{heading}\n{body}"
            else:
                full_text = body

            # If this section alone exceeds max_chunk_size, split it
            if len(full_text) > cfg.max_chunk_size:
                # Flush the buffer first, then emit the size-based
                # sub-chunks: the first starts the section (no overlap),
                # the rest are mid-section splits (overlap).
                flush_buffer()
                for i, sub_chunk in enumerate(_split_by_size(full_text, cfg)):
                    emit(sub_chunk, starts_section=(i == 0))
                continue

            # Try to add to current buffer
            if buffer:
                new_len = buffer_len + len("\n" + full_text)
            else:
                new_len = len(full_text)

            if new_len <= cfg.chunk_size:
                if buffer:
                    buffer.append((heading, full_text))
                    buffer_len = new_len
                else:
                    buffer = [(heading, full_text)]
                    buffer_len = len(full_text)
            else:
                # Flush buffer as a chunk
                flush_buffer()
                buffer = [(heading, full_text)]
                buffer_len = len(full_text)

        # Flush remaining
        flush_buffer()

        return StrategySplit(chunks=chunks, no_overlap=no_overlap)


# ---------------------------------------------------------------------------
# Sentence-based strategy
# ---------------------------------------------------------------------------


class SentenceStrategy(BaseStrategy):
    """Split text at sentence boundaries, respecting chunk size."""

    name = "sentence"

    def split_text(
        self, text: str, headings: list[str], cfg: SplitterConfig
    ) -> StrategySplit:
        if not text.strip():
            return StrategySplit(chunks=[])

        # Prepend heading context if available
        if headings:
            heading_ctx = "; ".join(headings)
            full_text = f"Context: {heading_ctx}.\n\n{text}"
        else:
            full_text = text

        # Split into sentences
        sentences = _split_sentences(full_text)
        # No section structure: every boundary is a continuation, so
        # overlap is allowed everywhere (flags default to False).
        return StrategySplit(chunks=_assemble_chunks(sentences, cfg))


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
    ) -> StrategySplit:
        if not text.strip():
            return StrategySplit(chunks=[])

        if headings:
            full_text = f"Context: {'; '.join(headings)}.\n\n{text}"
        else:
            full_text = text

        # No section structure: every boundary is a continuation, so
        # overlap is allowed everywhere (flags default to False).
        return StrategySplit(chunks=_split_by_size(full_text, cfg))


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
                f"Unknown strategy '{strategy}'. Available: {list(self._STRATEGIES)}"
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
        # Group pages by file and compute file hashes
        file_hashes: dict[str, str] = {}
        all_items: list[tuple[str, str, int, str, str, bool, str, str]] = []

        for page in pages:
            fp = page.file_path
            if fp not in file_hashes:
                file_hashes[fp] = self._compute_file_hash(fp)
            result = self._strategy.split_text(
                page.text, page.headings, self.config
            )
            for i, chunk_text in enumerate(result.chunks):
                all_items.append(
                    (
                        fp,
                        page.text,
                        page.page_number,
                        chunk_text,
                        file_hashes[fp],
                        result.no_overlap[i],
                        page.source_type,
                        page.source_root,
                    )
                )

        # Apply overlap and assign IDs
        return self._finalize_chunks(all_items)

    @staticmethod
    def _compute_file_hash(file_path: str) -> str:
        """Compute SHA-256 hash of a file's contents."""
        h = hashlib.sha256()
        try:
            with open(file_path, "rb") as f:
                while True:
                    block = f.read(8192)
                    if not block:
                        break
                    h.update(block)
        except (OSError, FileNotFoundError):
            return ""
        return h.hexdigest()

    def split_single_page(self, page: PageChunk) -> list[Chunk]:
        """Split a single page and return ``Chunk`` objects."""
        file_hash = self._compute_file_hash(page.file_path)
        result = self._strategy.split_text(page.text, page.headings, self.config)
        return self._build_chunks(page, result.chunks, file_hash=file_hash)

    @staticmethod
    def _compute_content_hash(text: str) -> str:
        """Compute a short SHA-256 hash of the chunk text."""
        return hashlib.sha256(text.encode()).hexdigest()[:16]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _build_chunks(
        self, page: PageChunk, texts: list[str], file_hash: str = ""
    ) -> list[Chunk]:
        """Convert raw text lists to ``Chunk`` objects with IDs."""
        chunks: list[Chunk] = []
        for idx, text in enumerate(texts):
            content_hash = self._compute_content_hash(text)
            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{page.file_path}/{page.page_number}/{idx}:{content_hash}",
                )
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=text,
                    file_path=page.file_path,
                    page_number=page.page_number,
                    chunk_index=idx,
                    file_hash=file_hash,
                    source_type=page.source_type,
                    source_root=page.source_root,
                )
            )
        return chunks

    def _finalize_chunks(
        self, items: list[tuple[str, str, int, str, str, bool, str, str]]
    ) -> list[Chunk]:
        """Build final ``Chunk`` list with overlap applied between pages.

        Overlap is prepended to a chunk unless the strategy flagged it
        as a section start (``no_overlap``) — e.g. ``heading_aware``
        never overlaps a chunk that begins with a heading, whether the
        boundary is within a page or across pages.
        """
        cfg = self.config
        chunks: list[Chunk] = []

        for global_index, (
            file_path,
            full_page_text,
            page_number,
            chunk_text,
            file_hash,
            no_overlap,
            source_type,
            source_root,
        ) in enumerate(items):
            # Apply overlap: prepend tail of previous chunk
            if chunks and cfg.overlap > 0 and chunks[-1].text and not no_overlap:
                overlap_text = self._get_overlap(chunks[-1].text, cfg.overlap)
                if overlap_text and not chunk_text.startswith(overlap_text):
                    chunk_text = overlap_text + "\n" + chunk_text

            content_hash = self._compute_content_hash(chunk_text)
            chunk_id = str(
                uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{file_path}/{page_number}/{global_index}:{content_hash}",
                )
            )
            chunks.append(
                Chunk(
                    id=chunk_id,
                    text=chunk_text,
                    file_path=file_path,
                    page_number=page_number,
                    chunk_index=global_index,
                    file_hash=file_hash,
                    source_type=source_type,
                    source_root=source_root,
                )
            )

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
        # Skip leading whitespace at the start of each iteration
        # to avoid slowly crawling through whitespace-only regions
        while start < text_len and text[start] in " \t\n\r\f\v":
            start += 1
        if start >= text_len:
            break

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
        else:
            # Chunk was all whitespace — skip to next non-whitespace char
            # to avoid slowly crawling through whitespace char by char
            next_content = next(
                (i for i, c in enumerate(text[start:], start) if not c.isspace()),
                text_len,
            )
            start = next_content
            continue

        start = break_pos

    return chunks
