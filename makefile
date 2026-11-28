# RAG System — Make targets
# Usage: make <target>

.PHONY: all install ingest retrieve server llama test clean help

PYTHON := python3

# ------------------------------------------------------------------
# Help
# ------------------------------------------------------------------
all: help

help:
	@echo "RAG System"
	@echo ""
	@echo "Targets:"
	@echo "  install   Create .venv and install the package (editable, with dev deps)"
	@echo "  ingest    Run the ingestion pipeline (process PDFs → Qdrant)"
	@echo "  retrieve  Start the interactive Q&A console over ingested documents"
	@echo "  server    Start the local LLM server (llama-server + models.ini)"
	@echo "  test      Run the test suite (pytest)"
	@echo "  clean     Remove generated files (qdrant_data, __pycache__)"
	@echo "  help      Show this help message"
	@echo ""
	@echo "  'llama' is an alias for 'server'."

# ------------------------------------------------------------------
# Install dependencies
# ------------------------------------------------------------------
install:
	@if [ ! -d ".venv" ]; then \
		echo "Creating virtual environment..."; \
		$(PYTHON) -m venv .venv; \
	fi
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -e '.[dev]'
	@echo "Dependencies installed."

# ------------------------------------------------------------------
# Run tests
# ------------------------------------------------------------------
# Usage:
#   make test                  # run the full suite
#   make test ARGS="-k rerank" # pass extra pytest args
#   make test ARGS="tests/test_retrieve"
test:
	@if [ ! -f ".venv/bin/python" ]; then \
		echo "Virtual environment not found. Run 'make install' first."; \
		exit 1; \
	fi
	. .venv/bin/activate && python -m pytest $(ARGS)

# ------------------------------------------------------------------
# Run ingestion pipeline
# ------------------------------------------------------------------
# Usage:
#   make ingest                  # process documents from config.yaml
#   make ingest ARGS="-v"        # verbose mode
#   make ingest ARGS="--documents ./data/*.pdf"
ingest:
	@if [ ! -f ".venv/bin/python" ]; then \
		echo "Virtual environment not found. Run 'make install' first."; \
		exit 1; \
	fi
	@if [ ! -f "config.yaml" ]; then \
		echo "config.yaml not found. Please create one."; \
		exit 1; \
	fi
	. .venv/bin/activate && python main.py ingest $(ARGS)

# ------------------------------------------------------------------
# Run retrieval/agent console
# ------------------------------------------------------------------
# Usage:
#   make retrieve                            # start the interactive console
#   make retrieve ARGS="--config /path.yaml" # use a custom config file
retrieve:
	@if [ ! -f ".venv/bin/python" ]; then \
		echo "Virtual environment not found. Run 'make install' first."; \
		exit 1; \
	fi
	@if [ ! -f "config.yaml" ]; then \
		echo "config.yaml not found. Please create one."; \
		exit 1; \
	fi
	. .venv/bin/activate && python main.py retrieve $(ARGS)

# ------------------------------------------------------------------
# Start local LLM server
# ------------------------------------------------------------------
# Serves the chat + embedding models (models.ini) on port 9931 — the
# OpenAI-compatible endpoint both workflows are configured to use.
server:
	llama-server --models-preset models.ini --port 9931

# Backwards-compatible alias for the old target name.
llama: server

# ------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------
clean:
	rm -rf qdrant_data
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned generated files."
