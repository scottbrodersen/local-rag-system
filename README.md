# Local RAG System

A local retrieval-augmented generation (RAG) system with two workflows:

- **Ingest** — reads PDF **and HTML** documents, splits them into semantically coherent chunks, embeds them (dense + sparse) through a local OpenAI-compatible embedding server, and stores them in an in-process Qdrant vector database.
- **Retrieve** — an interactive Q&A console that answers questions about the ingested documents: hybrid dense/sparse search merged with Reciprocal Rank Fusion, optional LLM re-ranking, and a local LLM that produces grounded, cited, streamed answers with multi-turn conversation memory.

Everything runs against local, OpenAI-compatible model servers (e.g. llama.cpp's `llama-server`, vLLM, or llamafile) — no cloud APIs required.

```mermaid
flowchart LR
    subgraph Ingest["Ingest (rag_system/ingest)"]
        PDF[PDF files] --> EXTRACT[PDFProcessor<br/>text + headings]
        HTML[HTML files] --> HPROC[HTMLProcessor<br/>strip by tag/class → Markdown]
        EXTRACT --> SPLIT[TextSplitter<br/>chunking strategy]
        HPROC --> SPLIT
        SPLIT --> EMB[Embedder<br/>dense + sparse]
        EMB --> QD[(Qdrant<br/>rag_chunks)]
    end

    subgraph Retrieve["Retrieve (rag_system/retrieve)"]
        Q[Question] --> HS[HybridSearcher<br/>dense + sparse, RRF]
        QD --> HS
        HS --> RR[LLM reranker]
        RR --> AGENT[AnswerAgent<br/>prompt + conversation]
        HS -. rerank: false .-> AGENT
        AGENT --> LLM[Local LLM<br/>streamed answer + citations]
    end
```

## Requirements

- Python ≥ 3.11
- An OpenAI-compatible model server that can serve both a chat model and an embedding model (e.g. llama.cpp's `llama-server`, vLLM, or llamafile)
- Model files for that server (one chat model, one embedding model)

## Installation

```bash
make install        # creates .venv and installs the package (editable)
```

or manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -e '.[dev]'
```

## Quick Start

```bash
make server         # start the local model server (llama-server, port 9931)
python main.py ingest      # chunk + embed PDFs and HTML documents into Qdrant
python main.py retrieve    # start the interactive Q&A console
```

`make server` runs llama-server with a local `models.ini` preset — that file is gitignored, so create it to point at your own model files. Any OpenAI-compatible server works instead, as long as it serves the endpoints configured in `config.yaml`. Both workflows read their settings from `config.yaml` at the project root. The shipped file points at `http://localhost:9931/v1` and `./qdrant_data`; its `documents` list points at the sample PDF in `data/` — replace it with your own PDFs and HTML folder globs, or override with `--documents`.

## CLI

`main.py` is a thin dispatcher for the two workflows:

```
usage: main.py <command> [command options]
```

The first argument selects the command; every argument after it is forwarded verbatim to the sub-package entry point, so each command keeps its own options and `--help` output. Sub-modules are imported lazily, so `ingest` never loads retrieval-only dependencies (and vice versa).

### Commands

| Command | Description | Forwards to |
| --- | --- | --- |
| `ingest` | Chunk PDFs and HTML documents and store them in Qdrant | `rag_system.ingest.pipeline.main` |
| `retrieve` | Interactive Q&A console over ingested documents | `rag_system.retrieve.console.main` |

### `ingest` options

| Option | Description |
| --- | --- |
| `--config CONFIG` | Path to config file (default: auto-detect `config.yaml` in the project root) |
| `--documents [DOCUMENTS ...]` | Override document paths from the config (PDF files, directories, and glob patterns; HTML as folder globs like `./data/site_1/*.html` or bare `.html` files) |
| `-v`, `--verbose` | Enable debug logging |

### `retrieve` options

| Option | Description |
| --- | --- |
| `--config CONFIG` | Path to config file (default: auto-detect `config.yaml` in the project root) |

### Global options

| Option | Description |
| --- | --- |
| `-h`, `--help` | Show the usage message and exit |

Run `python main.py <command> --help` for command-specific help.

**Exit codes:** `0` on success (and for `--help`), `2` on usage errors (missing or unknown command). Argument-parse errors inside a sub-command exit through argparse itself.

### Examples

```bash
python main.py ingest
python main.py ingest --documents ./data/*.pdf -v
python main.py ingest --documents './data/site_1/*.html'   # quoted: the shell passes the glob to Python
# Unquoted (./data/site_1/*.html) works too — the shell expands it into bare
# file paths, which are accepted and join the same set.
python main.py retrieve
python main.py retrieve --config /path/to/config.yaml
```

### Alternative entry points

The sub-packages remain independently runnable:

```bash
python -m rag_system.ingest.pipeline [options]   # same as: python main.py ingest
python -m rag_system.retrieve.console [options]  # same as: python main.py retrieve
rag-ingest [options]                             # console script installed by pip install -e '.[dev]'
```

Inside the retrieve console, ask questions and use the commands `/clear` (reset the conversation), `/status` (session info), and `/quit` (exit).

## Configuration

Both workflows are configured through the single `config.yaml` at the project root (loaded and validated by `rag_system/config.py` via Pydantic Settings):

| Section | Used by | Controls |
| --- | --- | --- |
| `documents` | ingest | Paths to process (PDF files, directories, glob patterns; HTML folder globs and bare `.html` files) |
| `chunking` | ingest | Splitting strategy, chunk size, overlap, heading detection |
| `html` | ingest | Tags/classes stripped from every HTML document before Markdown conversion |
| `embedding` | both | OpenAI-compatible endpoint, model, batch size, sparse vectors |
| `qdrant` | both | Storage path, collection name, vector size, distance metric |
| `retrieve` | retrieve | Chat LLM, hybrid search, conversation memory |

**HTML sets and re-ingest.** HTML documents are configured as folder globs (`./data/site_1/*.html`, or `./data/site_1/**/*.html` for nested pages); a bare `.html` file entry joins the set of its parent folder, and the resolved folder is stored in every chunk's `source_root` payload field. On re-ingest, each file's old chunks are deleted per file and a post-set sweep removes orphans from renamed or removed pages — see the ingest README's [HTML Source Sets](rag_system/ingest/README.md#html-source-sets) for the full mechanism and safety guards. A missing folder or a non-existent HTML file is skipped with a warning.

Full configuration references — defaults, validation rules, and guidance for each knob — live in the package READMEs below.

## Package Documentation

- **[Ingest package](rag_system/ingest/README.md)** — pipeline architecture, chunking strategy guide, document update strategy, logging, error handling, and the full `documents` / `chunking` / `html` / `embedding` / `qdrant` configuration reference.
- **[Retrieve package](rag_system/retrieve/README.md)** — search architecture (hybrid legs, RRF, re-ranking), conversation memory and compaction, failure behavior, and the full `retrieve` configuration reference.

## Makefile Targets

| Target | Description |
| --- | --- |
| `install` | Create `.venv` and install the package with dev dependencies (editable) |
| `ingest` | Run the ingestion pipeline (`python main.py ingest`) |
| `retrieve` | Start the interactive Q&A console (`python main.py retrieve`) |
| `server` | Start the local model server via llama-server (requires a local, gitignored `models.ini` preset) |
| `llama` | Alias for `server` |
| `test` | Run the test suite (pytest); pass extra args via `ARGS="..."` |
| `clean` | Remove generated files (`qdrant_data/`, `__pycache__/`) |
| `help` | Show target help |

## Testing

```bash
make test                    # full suite
make test ARGS="-k rerank"   # pass extra pytest arguments
```
## Dev Environment

Developed and tested on a MacBook Pro M2 Max 32 GB running Qwen3.8-27B-Q4_0 and nomic-embed-text-v1.5.f16 on llama.cpp.