# RAG Pipeline — Make targets
# Usage: make <target>

.PHONY: all install ingest retrieve clean help

PYTHON := python3

# ------------------------------------------------------------------
# Help
# ------------------------------------------------------------------
all: help

help:
	@echo "RAG Pipeline"
	@echo ""
	@echo "Targets:"
	@echo "  install   Install dependencies from requirements.txt"
	@echo "  ingest    Run the ingestion pipeline (process PDFs → Qdrant)"
	@echo "  retrieve  Run the retrieval/agent module (stub — Phase 2)"
	@echo "  llama     Start llama-server with embedding model"
	@echo "  clean     Remove generated files (qdrant_data, __pycache__)"
	@echo "  help      Show this help message"

# ------------------------------------------------------------------
# Install dependencies
# ------------------------------------------------------------------
install:
	@if [ ! -d ".venv" ]; then \
		echo "Creating virtual environment..."; \
		$(PYTHON) -m venv .venv; \
	fi
	. .venv/bin/activate && pip install --upgrade pip
	. .venv/bin/activate && pip install -e .
	@echo "Dependencies installed."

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
	. .venv/bin/activate && python -m src.ingest.pipeline $(ARGS)

# ------------------------------------------------------------------
# Run retrieval/agent module
# ------------------------------------------------------------------
# Usage:
#   make retrieve ARGS="<query>"
retrieve:
	@echo "Retrieval/agent module not yet implemented (Phase 2)."

# ------------------------------------------------------------------
# Start llama-server
# ------------------------------------------------------------------
llama:
	llama-server --models-preset models.ini --port 9931

# ------------------------------------------------------------------
# Cleanup
# ------------------------------------------------------------------
clean:
	rm -rf qdrant_data
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	@echo "Cleaned generated files."
