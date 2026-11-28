# Ingest Module

A modular RAG (Retrieval-Augmented Generation) chunking pipeline that reads PDF documents, splits them into meaningful chunks, generates embeddings, and stores them in a Qdrant vector database for semantic search.

## Table of Contents

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Workflow](#workflow)
- [Document Update Strategy](#document-update-strategy)
- [Configuration](#configuration)
  - [Full Configuration Reference](#full-configuration-reference)
  - [documents](#documents)
  - [chunking](#chunking)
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

The ingest module transforms unstructured PDF documents into searchable vector embeddings through a four-stage pipeline:

| Stage | Module | Description |
|-------|--------|-------------|
| 1 | `PDFProcessor` | Extracts text and headings from PDF files using `pdfplumber` |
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
    subgraph PDFs [Input Documents]
        P1[document1.pdf]
        P2[document2.pdf]
    end

    subgraph Extraction [Text Extraction]
        PROC[PDFProcessor<br/>pdfplumber]
        HEAD[Heading Detection<br/>font-size + bold + whitespace]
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
        PAYLOAD[Payload: file_path, page_number,<br/>chunk_index, text, file_hash]
    end

    P1 & P2 --> PROC
    PROC --> HEAD
    HEAD --> STRAT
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

1. **Document Discovery** — The pipeline resolves document paths from `config.yaml` or CLI `--documents` flags. It supports individual files, directories (recursive `*.pdf` glob), and glob patterns.

2. **Text Extraction** — Each PDF is opened with `pdfplumber`. Text is extracted page-by-page. Heading detection works in four steps: (1) find the page's modal (body) font height; (2) flag candidate words whose font height is at least `heading_size_ratio` × the body height (default 1.2) or whose font name contains "Bold"/"Black"; (3) group candidate words into lines by y-position; (4) confirm a line as a heading when the vertical gap above it is at least ~1× the body height (the first line on a page is always accepted). Purely numeric lines (page numbers) are never treated as headings.

3. **Text Splitting** — The selected strategy splits page text into chunks. Headings are preserved within chunks to maintain context. Overlap is applied per strategy: `heading_aware` overlaps only chunks split mid-section (never at heading boundaries), while `sentence` and `fixed_size` overlap all consecutive chunks.

4. **Embedding** — Chunks are sent in batches to the embedding server's OpenAI-compatible `/v1/embeddings` endpoint. Dense vectors come from the model; sparse vectors are generated client-side from term-frequency scores (each token scored `0.5 + 0.5 × tf/max_tf` — a max-frequency normalization, not TF-IDF).

5. **Storage** — Old chunks for each file are deleted first (enabling re-ingestion of updated documents), then the new chunks are upserted into Qdrant (with both dense and sparse vectors when `embedding.sparse` is enabled) using typed payload indexes for efficient filtering.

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

# Chunking settings
chunking:
  strategy: heading_aware      # One of: heading_aware, sentence, fixed_size
  chunk_size: 500              # Target chunk size in characters
  overlap: 50                  # Chars of previous chunk's tail prepended to the next (heading_aware: mid-section splits only; sentence/fixed_size: across pages only)
  max_chunk_size: 1000         # Hard limit — splits if exceeded
  heading_size_ratio: 1.2      # heading_aware: word is a heading candidate if font height >= body height × this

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
```

### Configuration Sections

#### `documents`

List of paths to process. Each entry can be:
- A direct file path: `./data/report.pdf`
- A directory (recursively finds all `.pdf` files): `./data/`
- A glob pattern: `./data/**/*.pdf`

Paths are resolved to absolute and sorted alphabetically for deterministic processing.

#### `chunking`

| Parameter | Default | Description |
|-----------|---------|-------------|
| `strategy` | `heading_aware` | Which text splitting strategy to use |
| `chunk_size` | `500` | Target size for each chunk in characters |
| `overlap` | `50` | Characters of the previous chunk's tail prepended to the next chunk. `heading_aware`: only mid-section splits, never at heading boundaries. `sentence`: across pages only (within-page overlap is sentence-based). `fixed_size`: across pages only |
| `max_chunk_size` | `1000` | Hard cap — chunks exceeding this are split regardless |
| `heading_size_ratio` | `1.2` | Heading-candidate threshold (`heading_aware` only) — a word whose font height is at least body height × this (or a Bold/Black typeface) is a heading candidate; must be > 1.0 |

**CLI override**: Use `--documents` to override the document list at runtime.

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

With `embedding.sparse: true` (the default) the collection stores **hybrid vectors**: both dense (semantic similarity) and sparse (keyword matching); with `sparse: false` it is dense-only and a chunk needs only a dense vector to be stored. Payload fields (`file_path`, `file_hash`, `page_number`, `chunk_index`, `text`) are indexed for efficient filtering.

## Chunking Strategy Guide

Choosing the right strategy depends on your document types and search requirements.

### Strategy Comparison

| Aspect | `heading_aware` | `sentence` | `fixed_size` |
|--------|-----------------|------------|--------------|
| **Best for** | Structured docs (reports, manuals, books) | Narrative text, articles | Technical docs, code, tables |
| **Semantic coherence** | ★★★★★ High — respects document structure | ★★★☆☆ Medium — sentence breaks can split ideas | ★★☆☆☆ Low — arbitrary boundaries |
| **Heading preservation** | Headings prepended to their section's text | `Context:` prefix on the page (first chunk only) | `Context:` prefix on the page (first chunk only) |
| **Overlap behavior** | Mid-section only — heading-boundary chunks are emitted verbatim | Within page: ~half of previous chunk's sentences; across pages: `overlap` chars | No overlap within a page; `overlap` chars across pages only |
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
- `sentence`: Within a page, overlap is measured in **sentences** — each new chunk starts with roughly half of the previous chunk's sentences, independent of the `overlap` setting. The `overlap` character setting applies only **across page boundaries**.
- `fixed_size`: No overlap is applied within a page; the `overlap` character setting applies only **across page boundaries**.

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
│   └── text_splitter.py  # Splitting strategies & core splitter
├── embedding/
│   └── embedder.py       # Dense + sparse embedding via an OpenAI-compatible API
└── storage/
    └── qdrant_store.py   # Qdrant collection management & upsert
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
- **Embedding failures**: The file's chunks are not stored; other files proceed
- **Upsert failures**: Logged with the file path; previous successful files are preserved

A summary is printed at completion showing documents processed, total pages, total chunks, vectors stored, and any errors encountered.
