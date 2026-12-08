# Ingest Module

A modular RAG (Retrieval-Augmented Generation) chunking pipeline that reads PDF **and HTML** documents, splits them into meaningful chunks, generates embeddings, and stores them in a Qdrant vector database for semantic search.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Workflow](#workflow)
- [Document Update Strategy](#document-update-strategy)
- [Configuration](#configuration)
  - [Full Configuration Reference](#full-configuration-reference)
  - [documents](#documents)
  - [chunking](#chunking)
  - [html](#html)
  - [embedding](#embedding)
  - [qdrant](#qdrant)
- [Chunking Strategy Guide](#chunking-strategy-guide)
  - [Strategy Comparison](#strategy-comparison)
  - [When to Use Each Strategy](#when-to-use-each-strategy)
  - [Overlap Configuration](#overlap-configuration)
  - [Chunk Size Guidelines](#chunk-size-guidelines)
- [Project Structure](#project-structure)
- [Logging](#logging)
- [Error Handling](#error-handling)

## Overview

The ingest module transforms PDF and HTML documents into searchable vector embeddings through a four-stage pipeline:

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | `PDFProcessor` | Extracts text and headings from PDF files using `pdfplumber` |
| 1 | `HTMLProcessor` | Converts HTML files to Markdown using BeautifulSoup (`lxml` parser) + `markdownify`: strips configured tags/classes, collects `h1`–`h6` as headings, one page per file |
| 2 | `TextSplitter` | Splits extracted text into semantically coherent chunks using configurable strategies |
| 3 | `Embedder` | Generates dense (semantic) embeddings via an OpenAI-compatible API; sparse (keyword) vectors are generated client-side |
| 4 | `QdrantStore` | Persists chunks in an in-process Qdrant instance — hybrid dense + sparse vectors by default, dense-only when `embedding.sparse` is false |

## Quick Start

```bash
# Run with default config.yaml
python -m rag_system.ingest.pipeline

# Use a custom config file
python -m rag_system.ingest.pipeline --config /path/to/config.yaml

# Override document paths from CLI
python -m rag_system.ingest.pipeline --documents ./data/*.pdf -v

# Use the top-level CLI
python main.py ingest
```

## Workflow

```mermaid
flowchart LR
    subgraph INPUT [Input Documents]
        P1[document1.pdf]
        P2[document2.pdf]
        H1[page1.html]
        H2[page2.html]
    end

    subgraph Extraction [Text Extraction]
        PROC[PDFProcessor<br/>pdfplumber]
        HEAD[Heading Detection<br/>font-size + bold + whitespace]
        HPROC[HTMLProcessor<br/>BeautifulSoup + markdownify]
    end

    subgraph Splitting [Text Chunking]
        STRAT[Strategy Router]
        HA[Heading-Aware]
        SENT[Sentence-Based]
        FIX[Fixed-Size]
    end

    subgraph Embedding [Vector Generation]
        EMB[Embedder<br/>OpenAI-compatible /v1 API]
        DENSE[Dense Vector<br/>semantic]
        SPARSE[Sparse Vector<br/>keyword / BM25]
    end

    subgraph Storage [Vector Database]
        QDRANT[QdrantStore<br/>rag_chunks]
        PAYLOAD[Payload: file_path, page_number,<br/>chunk_index, text, file_hash,<br/>source_type, source_root]
    end

    P1 & P2 --> PROC
    H1 & H2 --> HPROC
    PROC --> HEAD
    HEAD --> STRAT
    HPROC --> STRAT
    STRAT --> HA
    STRAT --> SENT
    STRAT --> FIX
    HA & SENT & FIX --> EMB
    EMB --> DENSE
    EMB --> SPARSE
    DENSE & SPARSE --> QDRANT
    QDRANT --> PAYLOAD
```

### Pipeline Details

1. **Document Discovery** — The pipeline resolves document paths from `config.yaml` or CLI `--documents` flags. PDFs: individual `.pdf` files, directories (recursive `*.pdf` glob), and glob patterns. HTML: folder globs (`<folder>/*.html`, or recursive `<folder>/**/*.html` — both map every match to the same set folder) and bare `.html` files (their set is the file's parent folder). A missing HTML folder or a non-existent HTML file is skipped with a warning. Collected HTML files are grouped into **source sets** (see below); `.htm` files are not collected yet.

2. **Text Extraction** — Each PDF is opened with `pdfplumber`. Text is extracted page-by-page. Heading detection works in four steps: (1) find the page's modal (body) font height; (2) flag candidate words whose font height is at least `heading_size_ratio` × the body height (default 1.2) or whose font name contains "Bold"/"Black"; (3) group candidate words into lines by y-position; (4) confirm a line as a heading when the vertical gap above it is at least ~1× the body height (the first line on a page is always accepted). Purely numeric lines (page numbers) are never treated as headings.

   **HTML extraction.** Each HTML file is decoded in a four-step order — a BOM (UTF-8/16/32) is authoritative, then a charset declared in the header (`<meta charset>` or an XML prolog, first 4 KiB) when it names a known codec and the bytes decode cleanly under it, then UTF-8, and finally Latin-1 on `UnicodeDecodeError` (which maps every byte and never fails) — parsed leniently with `lxml` (malformed markup such as unclosed tags is recovered, not an error), and stripped in two passes: first a built-in always-strip list (`head`, `title`, `script`, `style`, `noscript`, `template`), then the configured `html.strip_tags` and `html.strip_classes` — in both passes the matched element **and its entire subtree** are removed (tag names match case-insensitively, class names case-sensitively as in CSS). The plain text of every surviving `h1`–`h6` is collected as the page's headings in document order (empty headings skipped, repeated headings kept), and the remaining tree is converted to Markdown with `markdownify`: links are kept as `[text](href)`, images are dropped, tables become Markdown tables, and headings use the ATX style (`# Title`). Every HTML file yields exactly one page (`page_number=1`, `source_type="html"`).

3. **Text Splitting** — The selected strategy splits page text into chunks. Headings are preserved within chunks to maintain context; `heading_aware` recognizes both PDF-detected headings and ATX Markdown headings (`# … ######`), so HTML page structure drives section boundaries the same way. Overlap is applied per strategy: `heading_aware` overlaps only chunks split mid-section (never at heading boundaries), while `sentence` and `fixed_size` overlap all consecutive chunks.

4. **Embedding** — Chunks are sent in batches to the embedding server's OpenAI-compatible `/v1/embeddings` endpoint. Dense vectors come from the model; sparse vectors are generated client-side from term-frequency scores (each token scored `0.5 + 0.5 × tf/max_tf` — a max-frequency normalization, not TF-IDF).

5. **Storage** — Stale chunks are deleted before new ones land (enabling re-ingestion of updated documents): every file — PDF or HTML — is deleted per file by `file_path`, and after an HTML set's files are all processed, an orphan sweep deletes by `source_root` (excluding the set's own files) to remove chunks of pages that were renamed or removed. New chunks are then upserted into Qdrant (with both dense and sparse vectors when `embedding.sparse` is enabled) using typed payload indexes for efficient filtering. Deletion is only reached after extraction, splitting, and embedding succeed with non-empty chunks — a file that fails never triggers its deletion and keeps its old chunks.

### HTML Source Sets

Each HTML `documents` entry — a folder glob (`<folder>/*.html` or `<folder>/**/*.html`), or the parent folder of a bare `.html` file — forms a **source set**: the entry's resolved folder is the set's identity, and every chunk from the set's files stores it in the `source_root` payload field (PDF chunks store `source_type: "pdf"` and `source_root: ""`; HTML chunks store `source_type: "html"` and the folder).

Re-ingestion is two-phase:

1. **Per-file stale deletion** — exactly like PDFs, each HTML file's old chunks are deleted by `file_path` only after that file's extract → split → embed succeeds with non-empty chunks (the **safety invariant**: a file that fails keeps its old chunks — no cross-file data loss).
2. **Post-set orphan sweep** — after the set's files are all processed, the pipeline deletes by `source_root` **excluding the set's own files**, removing chunks of pages that were **renamed or removed** within the set (which per-file deletion cannot see). The exclusion makes the sweep safe even if every file in the set failed; a sweep failure is logged and non-fatal (it only leaves orphans behind).

A third guard is at the store level: deletion by an empty `source_root` is refused outright, since it would match every PDF chunk. Log lines: `Removed N stale chunk(s) for '<file>'` (per file, PDF and HTML alike) and `Removed N orphaned chunk(s) from HTML set '<folder>'` (the orphan sweep) confirm a set re-ingest.

## Document Update Strategy

The pipeline supports re-ingestion of updated documents. When a PDF is re-processed, old chunks are automatically deleted before new ones are inserted, ensuring the vector store stays in sync with the source files.

### How It Works

Before upserting a file's new chunks, the pipeline calls `delete_chunks_by_file_path()` which queries the Qdrant collection using a filter on the `file_path` payload field. All matching chunks are removed, then the newly processed chunks are upserted in their place.

This design has an important implication:

> **The file path must remain unchanged between the original ingestion and any updates.**

Because deletion relies on filtering by `file_path`, if a document is moved or renamed and processed under a new path, the pipeline will not find the old records to delete. The result is **duplicate entries** in the vector store — the old chunks under the original path remain, and the new chunks under the updated path are added alongside them.

### Recommended Practices

- **Use stable, canonical paths** for all documents. Prefer absolute paths or consistently relative paths.
- **Avoid moving or renaming** documents between runs. If a document must be relocated, delete the collection or manually remove stale chunks before re-ingesting.
- **Content changes within the same path** are handled seamlessly — the file's existing chunks are deleted and the full new chunk set is re-upserted on every run (chunk IDs embed a content hash, so re-ingesting an unchanged file produces identical point IDs and is idempotent).
- **Check the summary output** after each run. The log line `Removed N stale chunk(s) for '...'` confirms that old records were found and deleted.

### HTML Documents

HTML documents are managed as **source sets** (see [HTML Source Sets](#html-source-sets) under Pipeline Details), but the per-file `file_path` deletion applies to HTML files too — so the file-path constraint above applies to them as well. What sets add is a post-set **orphan sweep** by `source_root` (the resolved folder) that excludes the set's own files: it removes chunks of pages that were **renamed or removed** within the set, which per-file deletion cannot see, so renaming or removing pages is safe — the old chunks are cleaned up on the next run, and chunk IDs embed content hashes so unchanged pages re-upsert idempotently. The same per-file safety invariant applies (a failed file keeps its old chunks), and the sweep's exclusion of the set's own files keeps it safe even when files fail.

## Configuration

All configuration lives in `config.yaml` at the project root. The module uses Pydantic Settings for schema validation and defaults.

### Full Configuration Reference

```yaml
# ============================================================
# RAG Chunking Pipeline Configuration
# ============================================================

# Documents to process (absolute or relative paths)
# Supports: individual files, directories, glob patterns
documents:
  - ./data/document.pdf
  # - ./data/site_1/*.html   # HTML set: <folder>/*.html — the folder is the set's identity

# Chunking settings
chunking:
  strategy: heading_aware      # One of: heading_aware, sentence, fixed_size
  chunk_size: 500              # Target chunk size in characters
  overlap: 50                  # Chars of previous chunk's tail prepended to the next (heading_aware: mid-section splits only; sentence/fixed_size: all consecutive chunks)
  max_chunk_size: 1000         # Hard limit — splits if exceeded
  heading_size_ratio: 1.2      # heading_aware: word is a heading candidate if font height >= body height × this

# HTML ingestion settings
html:
  strip_tags: []               # e.g. [nav, footer, aside] — element + entire subtree removed
  strip_classes: []            # e.g. [breadcrumb, sidebar, ad] — element + entire subtree removed

# Embedding settings
embedding:
  api_url: http://localhost:9931/v1   # OpenAI-compatible endpoint of the embedding server
  model: embed-model                  # Model name/alias the server serves the embedding model under
  batch_size: 32                        # Texts per API call
  sparse: true                          # Generate sparse (keyword) vectors
  rate_limit_delay: 0.0                 # Seconds between batches
  max_tokens_per_minute: null           # Soft token rate limit

# Qdrant vector store settings
qdrant:
  storage_path: ./qdrant_data      # On-disk persistence directory
  collection_name: rag_chunks      # Collection name (created if absent)
  vector_size: 768                 # Dense vector dimensionality
  distance: Cosine                 # Cosine | DotProduct | Euclidean
  timeout: 30                      # HTTP request timeout (seconds)
```

### Configuration Sections

#### `documents`

List of paths to process. Each entry can be:
- A direct PDF file path: `./data/report.pdf`
- A directory (recursively finds all `.pdf` files): `./data/` — HTML files underneath a directory are **not** collected; HTML is opted in per folder via an explicit `*.html` glob
- A PDF glob pattern: `./data/**/*.pdf`
- An **HTML folder glob**: `./data/site_1/*.html` (or recursive `./data/site_1/**/*.html`) — every matched `.html` file joins one source set identified by the folder
- A **bare `.html` file**: `./data/site_1/page.html` — joins the set of its parent folder

HTML entry rules: the folder prefix must be a plain path (no glob magic inside the folder — `*/site/*.html` is not an HTML entry); a missing folder or a non-existent HTML file is skipped with a warning; `*.htm`-shaped globs are recognized but `.htm` files are not collected yet (a warning is logged). Paths are resolved to absolute and sorted alphabetically for deterministic processing.

#### `chunking`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strategy` | `heading_aware` | Which text splitting strategy to use |
| `chunk_size` | `500` | Target size for each chunk in characters |
| `overlap` | `50` | Characters of the previous chunk's tail prepended to the next chunk. `heading_aware`: only mid-section splits, never at heading boundaries. `sentence`: between all consecutive chunks (within and across pages), stacked on the within-page sentence overlap. `fixed_size`: between all consecutive chunks (within and across pages) |
| `max_chunk_size` | `1000` | Hard cap — chunks exceeding this are split regardless |
| `heading_size_ratio` | `1.2` | Heading-candidate threshold (`heading_aware` only) — a word whose font height is at least body height × this (or a Bold/Black typeface) is a heading candidate; must be > 1.0 |

**CLI override**: Use `--documents` to override the document list at runtime.

#### `html`

Settings applied to **every** HTML document before Markdown conversion:

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strip_tags` | `[]` | Tag names to remove — the matched element **and its entire subtree** are decomposed before conversion. Matched case-insensitively (lxml lowercases HTML tag names). Example: `[nav, footer, aside]` |
| `strip_classes` | `[]` | Class names to remove — every element carrying the class, with its subtree, is decomposed before conversion. Matched case-sensitively, as in CSS. Example: `[breadcrumb, sidebar, ad]` |

Built-in non-content elements (`head`, `title`, `script`, `style`, `noscript`, `template`) are always stripped before the configured strips, regardless of this section, so `<title>`/`<script>`/`<style>` content (including those placed in `<body>`) never reaches the Markdown output. Unknown keys under `html:` are ignored.

#### `embedding`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `api_url` | `http://localhost:9931/v1` | OpenAI-compatible URL of the embedding server |
| `model` | `embed-model` | Model name/alias the server serves the embedding model under |
| `batch_size` | `32` | How many texts to embed in one API call |
| `sparse` | `true` | Whether to generate sparse keyword vectors |
| `rate_limit_delay` | `0.0` | Fixed seconds to wait between batches |
| `max_tokens_per_minute` | `null` | Soft cap on token throughput (sliding 1-min window) |

The embedder implements:
- **Exponential backoff retries** (up to 3 attempts) on rate-limit or server errors
- **Token-rate limiting** — tracks tokens emitted per minute and pauses when the limit is approached
- **Empty-text filtering** — skips blank or whitespace-only texts before embedding

#### `qdrant`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `storage_path` | `./qdrant_data` | Directory for Qdrant on-disk data |
| `collection_name` | `rag_chunks` | Collection identifier |
| `vector_size` | `768` | Dimension of dense vectors (must match model output) |
| `distance` | `Cosine` | Distance metric for similarity search |
| `timeout` | `30` | HTTP request timeout in seconds |

With `embedding.sparse: true` (the default) the collection stores **hybrid vectors**: both dense (semantic similarity) and sparse (keyword matching); with `sparse: false` it is dense-only and a chunk needs only a dense vector to be stored. Payload fields (`file_path`, `file_hash`, `page_number`, `chunk_index`, `text`, `source_type`, `source_root`) are indexed for efficient filtering; on an existing collection the `source_type` / `source_root` keyword indexes are added best-effort at load time (failures are logged and non-fatal, since payload values are stored regardless of indexes).

## Chunking Strategy Guide

Choosing the right strategy depends on your document types and search requirements.

### Strategy Comparison

| Aspect | `heading_aware` | `sentence` | `fixed_size` |
|--------|-----------------|------------|--------------|
| **Best for** | Structured docs (reports, manuals, books) | Narrative text, articles | Technical docs, code, tables |
| **Semantic coherence** | ★★★★★ High — respects document structure | ★★★☆☆ Medium — sentence breaks can split ideas | ★★☆☆☆ Low — arbitrary boundaries |
| **Heading preservation** | Headings prepended to their section's text | `Context:` prefix on the page (first chunk only) | `Context:` prefix on the page (first chunk only) |
| **Overlap behavior** | Mid-section only — heading-boundary chunks are emitted verbatim | Within page: ~half of previous chunk's sentences, plus `overlap` chars; across pages: `overlap` chars | `overlap` chars between all consecutive chunks (within and across pages) |
| **Predictable chunk size** | Variable (section-dependent) | Variable (sentence-dependent) | Fixed within tolerance |
| **Complexity** | Highest | Medium | Lowest |

### When to Use Each Strategy

#### `heading_aware` (Recommended default)

Use this when your PDFs have clear structural elements — chapters, sections, numbered headings. This strategy:
- Splits at heading boundaries whenever possible
- Preserves headings within the chunks that contain their sections
- Falls back to size-based splitting when sections are too large
- Applies overlap **only at mid-section boundaries** — chunks that begin a new section are emitted verbatim, so a heading never carries dead text from the previous section

**Ideal for**: Legal documents, technical manuals, textbooks, policy documents — anything with hierarchical structure.

**Example output**:
```
"Chapter 3: Database Design
The database schema defines the structure...

Table 3.1: User schema columns..."

"Appendix A: API Reference
POST /api/v1/chunks
Creates a new chunk..."
```

Note the second chunk starts cleanly at its heading: `heading_aware` does not carry the previous chunk's tail across section boundaries.

#### `sentence`

Splits at sentence boundaries (`.`, `!`, `?`) and assembles sentences into chunks that respect `chunk_size`. A `Context: <headings>` line is prepended to the page text **before** splitting, so only the first chunk of each page carries the heading context.

**Ideal for**: News articles, blog posts, prose — documents without clear structural markers but with well-formed sentences.

**Consider when**:
- Documents have natural sentence boundaries
- You want better semantic boundaries than fixed-size
- You don't need heading-aware grouping

#### `fixed_size`

Splits text into roughly equal-sized character chunks, breaking at whitespace/newlines near the boundary for clean splits. A `Context: <headings>` line is prepended to the page text before splitting (first chunk of each page only).

**Ideal for**: Documents where you need predictable chunk sizes — batch processing, performance-sensitive pipelines, or documents with unusual formatting.

**Consider when**:
- You need consistent chunk sizes for downstream processing
- Documents lack headings, sentences, or any structure
- You're processing scanned/text-extracted content with unpredictable formatting

### Overlap Configuration

The `overlap` parameter controls how many characters of the previous chunk are prepended to the next — but how far it reaches depends on the strategy (see per-strategy semantics below). This is critical for:

- **Continuity**: Ensures sentences or ideas spanning chunk boundaries are captured in both chunks
- **Search recall**: A query term near a boundary appears in both chunks, increasing match probability

**Per-strategy semantics**:

- `heading_aware`: Overlap is applied **only where a chunk is split in the middle of a section** — the size-based sub-chunks of an oversized section, and a page that continues a section from the previous page. Chunks that begin a new section (a heading boundary) are emitted verbatim, whether the boundary falls within a page or across pages.
- `sentence`: Within a page, overlap is measured in **sentences** — when a chunk exceeds `max_chunk_size`, the next chunk starts with roughly half of the previous chunk's sentences, independent of the `overlap` setting. On top of that, the `overlap` character setting is applied between **all** consecutive chunks (within a page and across pages) unless a chunk already begins with that tail.
- `fixed_size`: The strategy itself adds no overlap; the `overlap` character setting is applied between **all** consecutive chunks (within a page and across pages).

**Guidelines**:
- `overlap = 0`: No overlap. Fastest but may lose context at boundaries.
- `overlap = chunk_size * 0.05–0.15` (5–15%): Recommended starting point.
- Higher overlap: Better recall but more storage and slower search.

**Trade-off**: Higher overlap means larger chunks and more storage, but better retrieval quality for boundary-spanning content.

### Chunk Size Guidelines

| Document Type | `chunk_size` | `max_chunk_size` | `overlap` |
|---------------|-------------|-------------------|-----------|
| Legal/policy | 500–800 | 1000–1500 | 50–100 |
| Technical docs | 300–500 | 700–1000 | 50 |
| General reading | 400–600 | 800–1200 | 50–75 |
| Fine-grained search | 200–300 | 500–600 | 25–50 |

Smaller chunks → more precise retrieval (less noise) but higher storage cost.
Larger chunks → fewer chunks, better context, but potentially noisier search results.

## Project Structure

```
rag_system/ingest/
├── pipeline.py           # Entry point — orchestrates the full pipeline
├── chunking/
│   ├── models.py         # Data models (PageChunk, Chunk)
│   ├── pdf_processor.py  # PDF text extraction & heading detection
│   ├── html_processor.py # HTML → Markdown extraction (BeautifulSoup + markdownify)
│   └── text_splitter.py  # Splitting strategies & core splitter
├── embedding/
│   └── embedder.py       # Dense + sparse embedding via an OpenAI-compatible API
└── storage/
    ├── qdrant_store.py   # Qdrant collection management & upsert
    └── sparse_ids.py     # Token → index mapping shared by stored and query sparse vectors
```

## Logging

The pipeline emits structured logs:
- **INFO**: File processing progress, chunk counts, upsert results
- **DEBUG**: Token rate-limit pauses (the embedder is the only component that logs at DEBUG level)
- **WARNING**: Empty chunks, skipped chunks (missing vectors)
- **ERROR**: Extraction failures, embedding errors, upsert exceptions

Enable verbose logging with `-v` or `--verbose` to see debug-level output.

## Error Handling

The pipeline is resilient to individual file failures:
- **Extraction errors**: Logged and the file is skipped; processing continues
- **HTML extraction**: Parsing is lenient — `lxml` recovers from malformed markup (unclosed tags, stray braces) instead of raising — and decoding ends in a Latin-1 fallback (BOM → declared charset → UTF-8 → Latin-1, which never fails), so the realistic extraction failures are `FileNotFoundError` and other `OSError`s; these log the file as an error and the run continues
- **Empty HTML files**: A file with no content (or whitespace-only) yields one page with empty text, the splitter produces no chunks, and the pipeline warns (`No chunks produced from ...`) — not an error
- **HTML entry problems**: A missing HTML folder or a non-existent bare `.html` file is skipped with a warning during document discovery, before processing starts
- **Set safety invariant**: Each HTML file's stale chunks are deleted (by `file_path`) only after that file has been extracted, split into non-empty chunks, and embedded — a file that fails keeps its old chunks, so a set whose files all fail keeps its existing chunks. The post-set orphan sweep (by `source_root`) excludes the set's own files, so it cannot delete chunks that a failed file kept
- **Embedding failures**: The file's chunks are not stored; other files proceed
- **Upsert failures**: Logged with the file path; previous successful files are preserved

A summary is printed at completion showing documents processed, total pages, total chunks, vectors stored, and any errors encountered.
