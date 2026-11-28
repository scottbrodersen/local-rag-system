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
| 3 | `Embedder` | Generates dense (semantic) and sparse (keyword) embeddings via an OpenAI-compatible API |
| 4 | `QdrantStore` | Persists chunks as hybrid-search vectors in an in-process Qdrant instance |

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
        HEAD[Heading Detection<br/>font-size + bold analysis]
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
        QDRANT[QdrantCollection<br/>rag_chunks]
        PAYLOAD[Payload: file_path,<br/>page_number, text, file_hash]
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

2. **Text Extraction** — Each PDF is opened with `pdfplumber`. Text is extracted page-by-page. Headings are detected using font-size analysis (words significantly larger than the body text mode) and bold typeface detection.

3. **Text Splitting** — The selected strategy splits page text into chunks. Headings are preserved within chunks to maintain context. Overlap is applied per strategy: `heading_aware` overlaps only chunks split mid-section (never at heading boundaries), while `sentence` and `fixed_size` overlap all consecutive chunks.

4. **Embedding** — Chunks are sent in batches to the embedding server's OpenAI-compatible `/v1/embeddings` endpoint. Both dense vectors (from the model) and sparse vectors (client-side TF-IDF-style scoring) are generated.

5. **Storage** — Old chunks for each file are deleted first (enabling re-ingestion of updated documents), then new chunks with both vector types are upserted into Qdrant with typed payload indexes for efficient filtering.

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
- **Content changes within the same path** are handled seamlessly — only the chunks whose content hash differs will be inserted as new points.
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
  overlap: 50                  # Previous chunk's tail prepended to the next (chars; heading_aware: mid-section splits only)
  max_chunk_size: 1000         # Hard limit — splits if exceeded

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
| `overlap` | `50` | Characters of the previous chunk's tail prepended to the next chunk (for `heading_aware`, only when the chunk is split mid-section — never at heading boundaries) |
| `max_chunk_size` | `1000` | Hard cap — chunks exceeding this are split regardless |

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

The collection stores **hybrid vectors**: both dense (semantic similarity) and sparse (keyword matching). Payload fields (`file_path`, `file_hash`, `page_number`, `chunk_index`, `text`) are indexed for efficient filtering.

## Chunking Strategy Guide

Choosing the right strategy depends on your document types and search requirements.

### Strategy Comparison

| Aspect | `heading_aware` | `sentence` | `fixed_size` |
|--------|-----------------|------------|--------------|
| **Best for** | Structured docs (reports, manuals, books) | Narrative text, articles | Technical docs, code, tables |
| **Semantic coherence** | ★★★★★ High — respects document structure | ★★★☆☆ Medium — sentence breaks can split ideas | ★★☆☆☆ Low — arbitrary boundaries |
| **Heading preservation** | Headings prepended to each chunk | Heading context added as prefix | Heading context added as prefix |
| **Overlap behavior** | Mid-section only — heading-boundary chunks are emitted verbatim | All consecutive chunks | All consecutive chunks |
| **Predictable chunk size** | Variable (section-dependent) | Variable (sentence-dependent) | Fixed within tolerance |
| **Complexity** | Highest | Medium | Lowest |

### When to Use Each Strategy

#### `heading_aware` (Recommended default)

Use this when your PDFs have clear structural elements — chapters, sections, numbered headings. This strategy:
- Splits at heading boundaries whenever possible
- Preserves the heading in each chunk for context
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

Splits at sentence boundaries (`.`, `!`, `?`) and assembles sentences into chunks that respect `chunk_size`. Prepends heading context as a prefix.

**Ideal for**: News articles, blog posts, prose — documents without clear structural markers but with well-formed sentences.

**Consider when**:
- Documents have natural sentence boundaries
- You want better semantic boundaries than fixed-size
- You don't need heading-aware grouping

#### `fixed_size`

Splits text into roughly equal-sized character chunks, breaking at whitespace/newlines near the boundary for clean splits. Also prepends heading context.

**Ideal for**: Documents where you need predictable chunk sizes — batch processing, performance-sensitive pipelines, or documents with unusual formatting.

**Consider when**:
- You need consistent chunk sizes for downstream processing
- Documents lack headings, sentences, or any structure
- You're processing scanned/text-extracted content with unpredictable formatting

### Overlap Configuration

The `overlap` parameter controls how many characters of the previous chunk are prepended to the next. This is critical for:

- **Continuity**: Ensures sentences or ideas spanning chunk boundaries are captured in both chunks
- **Search recall**: A query term near a boundary appears in both chunks, increasing match probability

**Per-strategy semantics**:

- `heading_aware`: Overlap is applied **only where a chunk is split in the middle of a section** — the size-based sub-chunks of an oversized section, and a page that continues a section from the previous page. Chunks that begin a new section (a heading boundary) are emitted verbatim, whether the boundary falls within a page or across pages.
- `sentence` / `fixed_size`: Overlap is applied to **every consecutive chunk** (within and across pages).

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
- **DEBUG**: Token rate-limit tracking, strategy details
- **WARNING**: Empty chunks, skipped chunks (missing vectors)
- **ERROR**: Extraction failures, embedding errors, upsert exceptions

Enable verbose logging with `-v` or `--verbose` to see debug-level output.

## Error Handling

The pipeline is resilient to individual file failures:
- **Extraction errors**: Logged and the file is skipped; processing continues
- **Embedding failures**: The file's chunks are not stored; other files proceed
- **Upsert failures**: Logged with the file path; previous successful files are preserved

A summary is printed at completion showing documents processed, total pages, total chunks, vectors stored, and any errors encountered.
