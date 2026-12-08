"""Tests for the makefile targets.

Recipes are verified with ``make -n`` (dry run — commands are printed,
never executed) so no servers, PDFs, or network access are needed.
``make help`` is run for real (it only echoes).
"""

from __future__ import annotations

import subprocess
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

SERVER_COMMAND = "llama-server --models-preset models.ini --port 9931"


def _make(*args: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["make", *args],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=60,
        check=True,
    )


# ------------------------------------------------------------------
# Recipe commands (dry run)
# ------------------------------------------------------------------


class TestTargetRecipes:
    """`make -n <target>` prints the recipe without running it."""

    def test_ingest_runs_main_py_ingest(self):
        result = _make("-n", "ingest")
        assert result.returncode == 0
        assert "python main.py ingest" in result.stdout

    def test_ingest_passes_args_through(self):
        result = _make("-n", "ingest", "ARGS=-v")
        assert result.returncode == 0
        assert "python main.py ingest -v" in result.stdout

    def test_retrieve_runs_main_py_retrieve(self):
        result = _make("-n", "retrieve")
        assert result.returncode == 0
        assert "python main.py retrieve" in result.stdout

    def test_retrieve_passes_args_through(self):
        result = _make("-n", "retrieve", "ARGS=--config /path/to/config.yaml")
        assert result.returncode == 0
        assert "python main.py retrieve --config /path/to/config.yaml" in result.stdout

    def test_server_starts_llama_server(self):
        result = _make("-n", "server")
        assert result.returncode == 0
        assert SERVER_COMMAND in result.stdout

    def test_llama_aliases_server(self):
        """The old target name still works as an alias for server."""
        result = _make("-n", "llama")
        assert result.returncode == 0
        assert SERVER_COMMAND in result.stdout

    def test_ingest_and_retrieve_go_through_main_py_only(self):
        """Workflow targets dispatch via main.py, not sub-package modules."""
        for target in ("ingest", "retrieve"):
            result = _make("-n", target)
            assert result.returncode == 0
            assert "rag_system.ingest.pipeline" not in result.stdout
            assert "rag_system.retrieve.console" not in result.stdout


# ------------------------------------------------------------------
# Help output
# ------------------------------------------------------------------


class TestHelp:
    """`make help` lists every target (runs for real — echoes only)."""

    def test_help_lists_all_targets(self):
        result = _make("help")
        assert result.returncode == 0
        for target in ("install", "ingest", "retrieve", "server", "test", "clean", "help"):
            assert target in result.stdout

    def test_help_no_longer_mentions_stub(self):
        result = _make("help")
        assert "stub" not in result.stdout
        assert "not yet implemented" not in result.stdout

    def test_help_documents_llama_alias(self):
        result = _make("help")
        assert "alias" in result.stdout


# ------------------------------------------------------------------
# .PHONY declarations
# ------------------------------------------------------------------


class TestPhony:
    def test_phony_includes_all_targets(self):
        result = _make("-np")
        assert result.returncode == 0
        phony_lines = [
            line for line in result.stdout.splitlines() if line.startswith(".PHONY:")
        ]
        assert phony_lines, "no .PHONY declaration found in make database"
        declared = set(phony_lines[-1].split()[1:])
        for target in ("all", "install", "ingest", "retrieve", "server", "llama", "test", "clean", "help"):
            assert target in declared
