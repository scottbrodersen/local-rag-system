"""RAG chunking pipeline entry point.

Orchestrates the full ingestion flow:
    PDFProcessor → TextSplitter → Embedder → QdrantStore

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
from collections.abc import Sequence
from pathlib import Path

from pdfminer.pdfexceptions import PDFException
from pdfplumber.utils.exceptions import PdfminerException

from rag_system.config import Config
from rag_system.ingest.chunking.pdf_processor import PDFProcessor
from rag_system.ingest.chunking.text_splitter import SplitterConfig, TextSplitter
from rag_system.ingest.embedding.embedder import Embedder
from rag_system.ingest.storage.qdrant_store import QdrantStore, SkippedChunk, UpsertResult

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


def _collect_pdf_paths(paths: list[str]) -> list[str]:
    """Filter to only PDF files and expand globs (``*.pdf``, ``**/*.pdf``).

    Glob patterns are recognised via ``glob.has_magic`` and MUST be checked
    before the suffix test: ``Path("./data/*.pdf").suffix`` is ``".pdf"``,
    so an unchecked pattern would be treated as a literal (non-existent)
    file and silently fail.
    """
    pdfs: list[str] = []
    for p in paths:
        if glob.has_magic(p):
            # Glob pattern (e.g. "./data/*.pdf"): expand relative to CWD
            # (or as-is when absolute).
            for match in sorted(glob.glob(p, recursive=True)):
                m = Path(match)
                if m.suffix.lower() == ".pdf" and m.is_file():
                    pdfs.append(str(m.resolve()))
        else:
            resolved = Path(p).resolve()
            if resolved.suffix.lower() == ".pdf":
                pdfs.append(str(resolved))
            elif resolved.is_dir():
                pdfs.extend(str(f) for f in sorted(resolved.rglob("*.pdf")) if f.is_file())
    return sorted(set(pdfs))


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
    doc_paths = _resolve_document_paths([], config)
    pdf_paths = _collect_pdf_paths(doc_paths)

    if not pdf_paths:
        logger.warning(
            "No PDF files found.  Add PDFs to ./data/ or set paths in config.yaml"
        )
        return {
            "documents_processed": 0,
            "total_pages": 0,
            "total_chunks": 0,
            "vectors_stored": 0,
            "errors": [],
        }

    logger.info("Found %d PDF(s) to process", len(pdf_paths))

    # --- Initialise components ---
    chunking = config.chunking
    processor = PDFProcessor(heading_size_ratio=chunking.heading_size_ratio)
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

    for file_path in pdf_paths:
        logger.info("Processing: %s", file_path)
        t0 = time.monotonic()

        # 1. Extract text from PDF
        # pdfplumber wraps pdfminer failures (malformed PDFs, encrypted
        # PDFs) in its own PdfminerException — a distinct class that is
        # NOT a ValueError — so it must be caught explicitly alongside
        # PDFException (covers unwrapped pdfminer errors in other
        # versions).  Without this, one bad PDF aborts the whole batch.
        try:
            pages = processor.extract_text(file_path)
        except (
            FileNotFoundError,
            ValueError,
            PDFException,
            PdfminerException,
        ) as exc:
            logger.error("Failed to extract text from %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": str(exc)})
            continue

        total_docs += 1
        total_pages += len(pages)
        logger.info("  Extracted %d page(s)", len(pages))

        # 2. Split into chunks
        try:
            chunks = splitter.split(pages)
        except ValueError as exc:
            logger.error("Failed to split %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": str(exc)})
            continue

        if not chunks:
            logger.warning("  No chunks produced from %s", file_path)
            continue

        logger.info("  Created %d chunk(s)", len(chunks))
        total_chunks += len(chunks)

        # 3. Generate embeddings
        chunk_texts = [c.text for c in chunks]
        try:
            result = embedder.embed_texts(chunk_texts, sparse=config.embedding.sparse)
        except RuntimeError as exc:
            logger.error("Embedding failed for %s: %s", file_path, exc)
            errors.append({"file": file_path, "error": str(exc)})
            continue

        # Attach vectors to chunks
        for i, chunk in enumerate(chunks):
            chunk.dense_vector = (
                result.dense_vectors[i] if i < len(result.dense_vectors) else None
            )
            chunk.sparse_vector = (
                result.sparse_vectors[i] if i < len(result.sparse_vectors) else None
            )

        # 3b. Delete old chunks for this file so stale data is cleaned up
        #     when content has changed (chunk IDs include a content hash).
        old_deleted = store.delete_chunks_by_file_path(file_path)
        if old_deleted:
            logger.info("  Removed %d stale chunk(s) for '%s'", old_deleted, file_path)

        # 4. Upsert this file's chunks immediately so partial progress
        #    is preserved even if later files fail.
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
        except Exception as exc:
            upsert_elapsed = time.monotonic() - upsert_t0
            logger.error(
                "Upsert failed for %s: %s (%.2fs)", file_path, exc, upsert_elapsed
            )
            errors.append({"file": file_path, "error": f"Upsert failed: {exc}"})
            continue

        elapsed = time.monotonic() - t0
        logger.info("  Embedding + upsert: %.2fs", elapsed)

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
        description="RAG Chunking Pipeline — ingest PDFs into Qdrant",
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
        help="Override document paths from config.yaml (supports file or directory)",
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
