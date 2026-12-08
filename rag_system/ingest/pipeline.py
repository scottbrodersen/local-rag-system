"""RAG chunking pipeline entry point.

Orchestrates the full ingestion flow:
    PDFProcessor / HTMLProcessor → TextSplitter → Embedder → QdrantStore

Usage::

    python -m rag_system.ingest.pipeline                  # run with default config.yaml
    python -m rag_system.ingest.pipeline --config path.yaml  # use a custom config file
    rag-ingest [--config ...] [--documents ...] [-v]       # installed console script
"""

from __future__ import annotations

import argparse
import glob
import logging
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

from pdfminer.pdfexceptions import PDFException
from pdfplumber.utils.exceptions import PdfminerException

from rag_system.config import Config
from rag_system.ingest.chunking.html_processor import HTMLProcessor
from rag_system.ingest.chunking.pdf_processor import PDFProcessor
from rag_system.ingest.chunking.text_splitter import SplitterConfig, TextSplitter
from rag_system.ingest.embedding.embedder import Embedder
from rag_system.ingest.storage.qdrant_store import (
    QdrantStore,
    SkippedChunk,
    UpsertResult,
)

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------


def _setup_logging(verbose: bool = False) -> None:
    """Configure basic logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _resolve_document_paths(documents: list[str], config: Config) -> list[str]:
    """Return an ordered list of document paths to process.

    The *config* object may carry a default ``documents`` list in
    config.yaml.  CLI ``--documents`` arguments take precedence.

    Returns paths sorted alphabetically for deterministic ordering.
    """
    if documents:
        return sorted(documents)
    return sorted(config.documents)


def _html_entry_folder(entry: str) -> str | None:
    """Return the plain folder prefix of an HTML folder-glob entry.

    HTML entries (plan decision 14) have the shape ``<folder>/*.html`` or
    ``<folder>/**/*.html`` where ``<folder>`` is a plain path with no glob
    magic — possibly empty, meaning the current working directory.

    Returns the folder prefix (``""`` for the CWD forms) when the entry
    matches, otherwise ``None``: non-glob entries, globs with magic inside
    the folder (e.g. ``*/site/*.html``), and ``.htm``-shaped globs (open
    question 1) all return ``None`` and fall through to the PDF branch.
    """
    if not glob.has_magic(entry):
        return None
    # Check the recursive form first: "<folder>/**/*.html" also ends with
    # "/*.html" (the "**" swallows the slash), so matching the shorter
    # suffix first would leave "**" in the folder.
    if entry.endswith("/**/*.html"):
        folder = entry[: -len("/**/*.html")]
        return None if any(c in folder for c in "*?[") else folder
    if entry.endswith("/*.html"):
        folder = entry[: -len("/*.html")]
        return None if any(c in folder for c in "*?[") else folder
    return None


def _assign_html_root(html_roots: dict[str, str], file_key: str, root: str) -> None:
    """Record *file_key* → *root*, warning when entries disagree.

    The same file can be reachable through several entries (e.g. a bare
    ``data/site_1/a.html`` plus a ``data/**/*.html`` glob, which assign
    different roots).  The last entry wins, but the conflict is logged
    so one set silently losing that file is not invisible.
    """
    prev = html_roots.get(file_key)
    if prev is not None and prev != root:
        logger.warning(
            "HTML file %s collected under two source roots (%s, %s); "
            "using %s — its chunks join the later entry's set",
            file_key,
            prev,
            root,
            root,
        )
    html_roots[file_key] = root


def _collect_document_paths(paths: list[str]) -> tuple[list[str], dict[str, str]]:
    """Collect document paths, splitting the work by format.

    Returns ``(doc_paths, html_roots)``:

    * ``doc_paths`` — sorted, de-duplicated absolute paths of the PDF and
      HTML files to process.
    * ``html_roots`` — maps each collected HTML file (resolved path) to
      the resolved folder that identifies its source set (plan decision
      13).  PDF files are not in the map.

    Entry handling:

    * HTML folder globs ``<folder>/*.html`` / ``<folder>/**/*.html``
      (decision 14) — the folder must exist or the entry is skipped with
      a warning (decision 15).  Both forms map every match to the same
      folder.
    * Bare ``.html`` files (decision 16) — accepted, so a glob written
      unquoted in a shell (which expands to bare file paths) joins the
      same set: the set folder is the file's resolved parent.  A
      non-existent file is skipped with a warning.
    * Everything else — the existing PDF semantics: plain ``.pdf`` files,
      directories (recursive ``*.pdf``), and any other glob (expanded and
      suffix-filtered to ``.pdf``).  A glob that matches files but none
      are ``.pdf`` logs a typo warning naming the entry; a
      ``*.htm``-shaped glob additionally warns that ``.htm`` is not
      collected (open question 1).

    Glob patterns are recognised via ``glob.has_magic`` and MUST be
    checked before the suffix test: ``Path("./data/*.pdf").suffix`` is
    ``".pdf"``, so an unchecked pattern would be treated as a literal
    (non-existent) file and silently fail.
    """
    doc_paths: list[str] = []
    html_roots: dict[str, str] = {}

    for p in paths:
        if glob.has_magic(p):
            folder = _html_entry_folder(p)
            if folder is not None:
                # HTML folder glob (decision 14)
                if not Path(folder).is_dir():
                    logger.warning("HTML folder not found, skipping: %s", p)
                    continue
                root = str(Path(folder).resolve())
                for match in sorted(glob.glob(p, recursive=True)):
                    m = Path(match)
                    if m.suffix.lower() == ".html" and m.is_file():
                        resolved = str(m.resolve())
                        doc_paths.append(resolved)
                        _assign_html_root(html_roots, resolved, root)
            else:
                # PDF branch (existing semantics)
                matches = [Path(m) for m in sorted(glob.glob(p, recursive=True))]
                files = [m for m in matches if m.is_file()]
                for m in files:
                    if m.suffix.lower() == ".pdf":
                        doc_paths.append(str(m.resolve()))
                if files and not any(m.suffix.lower() == ".pdf" for m in files):
                    # Matches exist but none are PDFs — surfaces typos
                    # (e.g. "*.pdF") instead of ingesting nothing silently.
                    logger.warning(
                        "Glob '%s' matched %d file(s) but none are PDF", p, len(files)
                    )
                    if p.endswith("*.htm"):
                        logger.warning(
                            "Glob '%s' looks like a .htm pattern; .htm entries are "
                            "not collected yet (open question 1)",
                            p,
                        )
        else:
            resolved = Path(p).resolve()
            if resolved.suffix.lower() == ".pdf":
                doc_paths.append(str(resolved))
            elif resolved.suffix.lower() == ".html":
                # Bare HTML file (decision 16): its set is the parent folder.
                if resolved.is_file():
                    doc_paths.append(str(resolved))
                    _assign_html_root(html_roots, str(resolved), str(resolved.parent))
                else:
                    logger.warning("HTML file not found, skipping: %s", p)
            elif resolved.suffix.lower() == ".htm":
                # Not collected yet (open question 1) — warn per file,
                # consistent with the ``*.htm`` glob warning.
                logger.warning(
                    "Bare .htm file '%s' is not collected yet (open question 1)", p
                )
            elif resolved.is_dir():
                doc_paths.extend(
                    str(f) for f in sorted(resolved.rglob("*.pdf")) if f.is_file()
                )

    return sorted(set(doc_paths)), html_roots


@dataclass(frozen=True)
class HtmlSet:
    """A set of HTML files that share one ``source_root`` identity.

    ``root`` is the resolved folder of the ``documents`` entry that
    contributed these files (plan decision 13); every chunk from
    ``files`` stores it as its ``source_root`` payload field.
    """

    root: str
    files: list[str]


def _group_html_sets(paths: list[str], html_roots: dict[str, str]) -> list[HtmlSet]:
    """Group collected HTML files into source sets (plan Task 8).

    ``html_roots`` maps each collected HTML file to the resolved folder
    that identifies its set.  Files sharing a folder form one set.  Sets
    are returned in the order of their first file in the (already
    sorted) ``paths`` list, and each set's files are sorted.
    """
    files_by_root: dict[str, list[str]] = {}
    for p in paths:
        root = html_roots.get(p)
        if root is None:
            continue
        files_by_root.setdefault(root, []).append(p)

    sets: list[HtmlSet] = []
    seen: set[str] = set()
    for p in paths:
        root = html_roots.get(p)
        if root is None or root in seen:
            continue
        seen.add(root)
        sets.append(HtmlSet(root=root, files=sorted(files_by_root[root])))
    return sets


# ------------------------------------------------------------------
# Core pipeline
# ------------------------------------------------------------------


def run_pipeline(
    config: Config,
    *,
    verbose: bool = False,
) -> dict:
    """Execute the full chunking pipeline.

    Parameters
    ----------
    config :
        Parsed configuration.
    verbose :
        Enable debug-level logging.

    Returns
    -------
    dict
        Summary with ``documents_processed``, ``total_pages``,
        ``total_chunks``, and ``vectors_stored``.
    """
    _setup_logging(verbose=verbose)

    # Resolve document paths
    entries = _resolve_document_paths([], config)
    doc_paths, html_roots = _collect_document_paths(entries)

    if not doc_paths:
        logger.warning(
            "No documents found. Add PDFs to ./data/ or configure HTML "
            "folder globs (e.g. ./data/site_1/*.html) or bare .html file "
            "paths in config.yaml"
        )
        return {
            "documents_processed": 0,
            "total_pages": 0,
            "total_chunks": 0,
            "vectors_stored": 0,
            "errors": [],
        }

    logger.info("Found %d document(s) to process", len(doc_paths))

    html_sets = _group_html_sets(doc_paths, html_roots)
    if html_sets:
        logger.debug(
            "Found %d HTML document(s) across %d source set(s)",
            len(html_roots),
            len(html_sets),
        )

    # --- Initialise components ---
    chunking = config.chunking
    # Pass the configured heading-size ratio through to the processor
    pdf_processor = PDFProcessor(heading_size_ratio=chunking.heading_size_ratio)
    html_processor = HTMLProcessor(
        strip_tags=config.html.strip_tags,
        strip_classes=config.html.strip_classes,
    )
    # Exception types per format (see _process_file).  `.htm` files are
    # not collected until open question 1 is resolved.
    extraction_errors = {
        ".pdf": (FileNotFoundError, ValueError, PDFException, PdfminerException),
        # OSError covers FileNotFoundError; parsing is lenient and decoding
        # falls back internally, so OSError + ValueError are the realistic
        # HTML failures.
        ".html": (OSError, ValueError),
    }
    splitter = TextSplitter(
        SplitterConfig(
            strategy=chunking.strategy,
            chunk_size=chunking.chunk_size,
            overlap=chunking.overlap,
            max_chunk_size=chunking.max_chunk_size,
        )
    )
    embedder = Embedder(
        api_url=config.embedding.api_url,
        model=config.embedding.model,
        batch_size=config.embedding.batch_size,
        rate_limit_delay=config.embedding.rate_limit_delay,
        max_tokens_per_minute=config.embedding.max_tokens_per_minute,
    )
    store = QdrantStore(
        storage_path=config.qdrant.storage_path,
        collection_name=config.qdrant.collection_name,
        vector_size=config.qdrant.vector_size,
        distance=config.qdrant.distance,
        timeout=config.qdrant.timeout,
        sparse=config.embedding.sparse,
    )

    # Ensure the Qdrant collection exists
    store.create_or_load_collection()

    # --- Pipeline ---
    total_pages = 0
    total_docs = 0
    total_chunks = 0
    total_vectors_stored = 0
    total_skipped: list[SkippedChunk] = []
    errors: list[dict] = []

    # Build the ordered unit list: each PDF file is its own unit (per-file
    # stale-chunk deletion, unchanged flow); each HTML set is one unit
    # positioned at its first file in the sorted document list, and the
    # set's files are processed in sorted order.
    set_of_file: dict[str, HtmlSet] = {f: s for s in html_sets for f in s.files}
    units: list[tuple[str, object]] = []
    seen_roots: set[str] = set()
    for p in doc_paths:
        s = set_of_file.get(p)
        if s is None:
            units.append(("file", p))
        elif s.root not in seen_roots:
            seen_roots.add(s.root)
            units.append(("set", s))

    def _process_file(
        file_path: str,
        processor: PDFProcessor | HTMLProcessor,
        extraction_errors: tuple[type[Exception], ...],
        pre_upsert: Callable[[str], None],
        source_root: str | None = None,
    ) -> None:
        """Process one document: extract → split → embed → upsert.

        ``pre_upsert`` performs the file's own stale-chunk deletion
        (per file, by file path — PDF and HTML alike; see the
        caller's closures).  ``source_root`` (HTML sets only) is
        stamped onto every extracted page before splitting so the
        splitter propagates it onto the chunks and the store persists it
        in the payload.  A failure at any stage records a per-file error
        and returns; the caller continues with the next file/unit.
        """
        nonlocal total_pages, total_docs, total_chunks, total_vectors_stored

        logger.info("Processing: %s", file_path)
        t0 = time.monotonic()

        # 1. Extract text (PDF or HTML).
        #
        # PDF: pdfplumber wraps pdfminer failures (malformed PDFs,
        # encrypted PDFs) in its own PdfminerException — a distinct class
        # that is NOT a ValueError — so it must be caught explicitly
        # alongside PDFException (covers unwrapped pdfminer errors in
        # other versions).  Without this, one bad PDF aborts the whole
        # batch.
        #
        # HTML: parsing is lenient and decoding falls back internally, so
        # the realistic failures are OSError (file read) and ValueError.
        try:
            pages = processor.extract_text(file_path)
        except extraction_errors as exc:
            logger.error("Failed to extract text from %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": str(exc)})
            return

        # HTML sets: stamp the set identity onto every extracted page.
        # The processor contract is unchanged — ``HTMLProcessor`` leaves
        # ``source_root`` at the "" default and the pipeline assigns it
        # here, after extraction (Task 8).  PDF pages keep "".
        if source_root:
            for page in pages:
                page.source_root = source_root

        total_docs += 1
        total_pages += len(pages)
        logger.info("  Extracted %d page(s)", len(pages))

        # 2. Split into chunks
        try:
            chunks = splitter.split(pages)
        except ValueError as exc:
            logger.error("Failed to split %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": str(exc)})
            return

        if not chunks:
            logger.warning("  No chunks produced from %s", file_path)
            return

        logger.info("  Created %d chunk(s)", len(chunks))
        total_chunks += len(chunks)

        # 3. Generate embeddings
        chunk_texts = [c.text for c in chunks]
        try:
            result = embedder.embed_texts(chunk_texts, sparse=config.embedding.sparse)
        except RuntimeError as exc:
            logger.error("Embedding failed for %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": str(exc)})
            return

        # Attach vectors to chunks
        for i, chunk in enumerate(chunks):
            chunk.dense_vector = (
                result.dense_vectors[i] if i < len(result.dense_vectors) else None
            )
            chunk.sparse_vector = (
                result.sparse_vectors[i] if i < len(result.sparse_vectors) else None
            )

        # 3b. Delete this file's stale chunks (per file, by file path —
        # PDF and HTML alike) so stale data is cleaned up when content
        # has changed (chunk IDs include a content hash).
        # Reached only after extraction/splitting/embedding with
        # non-empty chunks, so a file that fails never triggers its
        # deletion: its old chunks are kept (the safety invariant —
        # per-file blast radius, no cross-file data loss; an HTML set's
        # orphaned chunks from renamed/removed files are swept
        # separately after the set).
        # Qdrant errors here are not limited to OSError/RuntimeError (a
        # local-Qdrant upsert failure, e.g. a vector-size mismatch after a
        # model change, raises plain ValueError), so a narrow catch would
        # abort the whole batch.  A deletion failure skips this file's
        # upsert (avoids duplicating chunks next to stale ones); the
        # other files in the unit are unaffected.
        try:
            pre_upsert(file_path)
        except Exception as exc:  # noqa: BLE001 — keep the batch alive through per-file Qdrant errors
            logger.error("Stale-chunk deletion failed for %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": f"Deletion failed: {exc}"})
            return

        # 4. Upsert this file's chunks immediately so partial progress
        #    is preserved even if later units fail.
        upsert_t0 = time.monotonic()
        try:
            upsert_result: UpsertResult = store.upsert_chunks(
                chunks,
                require_sparse=config.embedding.sparse,
            )
            upsert_elapsed = time.monotonic() - upsert_t0

            total_vectors_stored += upsert_result.upserted
            total_skipped.extend(upsert_result.skipped)

            if upsert_result.skipped:
                logger.warning(
                    "  %d chunk(s) skipped during upsert (missing vectors): %s",
                    len(upsert_result.skipped),
                    "; ".join(s.reason for s in upsert_result.skipped),
                )

            logger.info(
                "  Upserted %d/%d vectors into Qdrant in %.2fs",
                upsert_result.upserted,
                upsert_result.total,
                upsert_elapsed,
            )
        except Exception as exc:  # noqa: BLE001 — keep the batch alive through per-unit Qdrant errors (ValueError locally; ApiException/UnexpectedResponse remotely)
            upsert_elapsed = time.monotonic() - upsert_t0
            logger.error(
                "Upsert failed for %s: %s (%.2fs)", file_path, exc, upsert_elapsed
            )
            errors.append({"file": file_path, "error": f"Upsert failed: {exc}"})
            return

        elapsed = time.monotonic() - t0
        logger.info("  Embedding + upsert: %.2fs", elapsed)

    def _delete_pdf_file(file_path: str) -> None:
        """Per-PDF stale-chunk deletion (unchanged single-file behaviour)."""
        old_deleted = store.delete_chunks_by_file_path(file_path)
        if old_deleted:
            logger.info("  Removed %d stale chunk(s) for '%s'", old_deleted, file_path)

    # --- Process units in order ---
    # PDFs keep the existing per-file flow.  HTML set files are deleted
    # per file (the same safety invariant as PDFs: a file that fails
    # keeps its old chunks — no cross-file data loss), and after the
    # set completes its orphaned chunks — those of renamed or removed
    # files that per-file deletion cannot see — are swept by source
    # root, excluding the set's own files (each already deleted-then-
    # upserted, or kept intact because it failed).
    for kind, unit in units:
        if kind == "file":
            _process_file(
                unit,
                pdf_processor,
                extraction_errors[".pdf"],
                lambda fp: _delete_pdf_file(fp),
            )
        else:
            html_set: HtmlSet = unit

            def _delete_html_set(file_path: str) -> None:
                # Per-file stale deletion: a file that fails keeps its
                # old chunks (no cross-file data loss).
                old_deleted = store.delete_chunks_by_file_path(file_path)
                if old_deleted:
                    logger.info(
                        "  Removed %d stale chunk(s) for '%s'",
                        old_deleted,
                        file_path,
                    )

            for file_path in html_set.files:
                _process_file(
                    file_path,
                    html_processor,
                    extraction_errors[".html"],
                    _delete_html_set,
                    source_root=html_roots[file_path],
                )

            # Orphan cleanup: chunks of renamed/removed files (which
            # per-file deletion cannot see).  Safe: the exclusion keeps
            # chunks of files still in the set — each either just
            # upserted, or kept intact because it failed.  A failure
            # here only leaves orphans behind (the pre-fix behaviour),
            # so it is logged and recorded, not fatal.
            try:
                orphans = store.delete_chunks_by_source_root(
                    html_set.root, exclude_file_paths=html_set.files
                )
            except Exception as exc:  # noqa: BLE001 — keep the batch alive through per-set Qdrant errors
                logger.error(
                    "Orphan cleanup failed for HTML set '%s': %s",
                    html_set.root,
                    exc,
                )
                errors.append(
                    {"file": html_set.root, "error": f"Orphan cleanup failed: {exc}"}
                )
            else:
                if orphans:
                    logger.info(
                        "  Removed %d orphaned chunk(s) from HTML set '%s'",
                        orphans,
                        html_set.root,
                    )

    # --- Summary ---
    summary = {
        "documents_processed": total_docs,
        "total_pages": total_pages,
        "total_chunks": total_chunks,
        "vectors_stored": total_vectors_stored,
        "errors": errors,
    }

    # Print summary
    _print_summary(summary)

    return summary


def _print_summary(summary: dict) -> None:
    """Pretty-print the pipeline summary."""
    print()
    print("=" * 60)
    print("  Chunking Pipeline Summary")
    print("=" * 60)
    print(f"  Documents processed : {summary['documents_processed']}")
    print(f"  Total pages         : {summary['total_pages']}")
    print(f"  Total chunks        : {summary['total_chunks']}")
    print(f"  Vectors stored      : {summary['vectors_stored']}")
    if summary["errors"]:
        print(f"  Errors              : {len(summary['errors'])}")
        for err in summary["errors"]:
            print(f"    - {err['file']}: {err['error']}")
    else:
        print("  Errors              : None")
    print("=" * 60)
    print()


# ------------------------------------------------------------------
# CLI
# ------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="RAG Chunking Pipeline — ingest PDFs and HTML documents into Qdrant",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (default: auto-detect in project root)",
    )
    parser.add_argument(
        "--documents",
        nargs="*",
        default=None,
        help=(
            "Override document paths from config.yaml (PDF files/dirs/globs; "
            "HTML as folder globs like ./data/site_1/*.html or bare .html files)"
        ),
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict:
    """CLI entry point."""
    args = parse_args(argv)

    # Load configuration
    config_path = args.config
    if config_path:
        config = Config.from_file(config_path)
    else:
        config = Config()

    # Override document paths via CLI
    if args.documents:
        config.documents = args.documents

    return run_pipeline(config, verbose=args.verbose)


def cli(argv: Sequence[str] | None = None) -> int:
    """Console-script entry point (``rag-ingest``).

    Wraps :func:`main` so the installed entry point exits with a
    proper integer status code.  ``main()`` returns the pipeline
    summary dict, which ``sys.exit()`` would print to stderr and
    treat as a failure (exit code 1) — the wrapper swallows the
    summary and returns ``0`` once the pipeline completes (per-file
    failures are reported in the summary, matching the
    ``python -m rag_system.ingest.pipeline`` behaviour).
    """
    main(argv)
    return 0


if __name__ == "__main__":
    main()
