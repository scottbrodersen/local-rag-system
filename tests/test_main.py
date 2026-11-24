"""Tests for the top-level CLI dispatcher (``main.py``).

Covers command dispatch, verbatim argument forwarding, exit codes,
usage/help output, lazy sub-package imports, and the real CLI surface
via subprocess (``--help`` only — no servers required).
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from unittest.mock import patch

import main as main_module
from main import USAGE, COMMANDS, main

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------
# Dispatch & argument forwarding
# ------------------------------------------------------------------


class TestDispatch:
    """main() routes the first argument to the right sub-package."""

    def test_ingest_dispatches_to_pipeline_main(self):
        with patch("rag_system.ingest.pipeline.main") as mock_ingest:
            rc = main(["ingest"])
        assert rc == 0
        mock_ingest.assert_called_once_with([])

    def test_ingest_forwards_options_verbatim(self):
        rest = ["--documents", "a.pdf", "b.pdf", "--config", "x.yaml", "-v"]
        with patch("rag_system.ingest.pipeline.main") as mock_ingest:
            rc = main(["ingest", *rest])
        assert rc == 0
        mock_ingest.assert_called_once_with(rest)

    def test_retrieve_dispatches_to_console_main(self):
        with patch("rag_system.retrieve.console.main") as mock_retrieve:
            rc = main(["retrieve"])
        assert rc == 0
        mock_retrieve.assert_called_once_with([])

    def test_retrieve_forwards_options_verbatim(self):
        rest = ["--config", "/tmp/custom.yaml"]
        with patch("rag_system.retrieve.console.main") as mock_retrieve:
            rc = main(["retrieve", *rest])
        assert rc == 0
        mock_retrieve.assert_called_once_with(rest)

    def test_subcommand_return_values_are_ignored(self):
        """The dispatcher owns the exit code; sub-main returns are ignored.

        ``pipeline.main`` returns a summary dict and ``console.main``
        returns a Console — neither is a valid exit code, so the
        dispatcher must not propagate them.
        """
        with patch(
            "rag_system.ingest.pipeline.main",
            return_value={"documents_processed": 3},
        ):
            assert main(["ingest"]) == 0
        sentinel = object()
        with patch("rag_system.retrieve.console.main", return_value=sentinel):
            assert main(["retrieve"]) == 0

    def test_ingest_does_not_import_retrieve_console(self):
        """Lazy imports: dispatching ingest must not load the console."""
        saved = sys.modules.pop("rag_system.retrieve.console", None)
        try:
            with patch("rag_system.ingest.pipeline.main"):
                main(["ingest"])
            assert "rag_system.retrieve.console" not in sys.modules
        finally:
            if saved is not None:
                sys.modules["rag_system.retrieve.console"] = saved

    def test_none_uses_sys_argv(self):
        with (
            patch.object(sys, "argv", ["main.py", "ingest", "-v"]),
            patch("rag_system.ingest.pipeline.main") as mock_ingest,
        ):
            rc = main(None)
        assert rc == 0
        mock_ingest.assert_called_once_with(["-v"])


# ------------------------------------------------------------------
# Usage & help
# ------------------------------------------------------------------


class TestUsage:
    """No-arg, --help, and unknown-command behaviour."""

    def test_no_args_prints_usage_to_stderr_and_returns_2(self, capsys):
        assert main([]) == 2
        captured = capsys.readouterr()
        assert "usage" in captured.err
        assert "ingest" in captured.err
        assert "retrieve" in captured.err
        assert captured.out == ""

    def test_help_flag_prints_usage_to_stdout_and_returns_0(self, capsys):
        assert main(["--help"]) == 0
        captured = capsys.readouterr()
        assert "usage" in captured.out
        assert "ingest" in captured.out
        assert "retrieve" in captured.out
        assert captured.err == ""

    def test_short_help_flag(self, capsys):
        assert main(["-h"]) == 0
        assert "usage" in capsys.readouterr().out

    def test_unknown_command_returns_2_and_names_it(self, capsys):
        assert main(["frobnicate"]) == 2
        captured = capsys.readouterr()
        assert "frobnicate" in captured.err
        assert "usage" in captured.err
        assert captured.out == ""

    def test_usage_text_lists_all_commands(self):
        for command in COMMANDS:
            assert command in USAGE


# ------------------------------------------------------------------
# Real CLI surface (subprocess; --help only — no servers needed)
# ------------------------------------------------------------------


class TestCliSubprocess:
    """Run the actual main.py to verify the user-facing behaviour."""

    def _run(self, *args: str) -> subprocess.CompletedProcess:
        return subprocess.run(
            [sys.executable, str(PROJECT_ROOT / "main.py"), *args],
            capture_output=True,
            text=True,
            cwd=PROJECT_ROOT,
            timeout=120,
        )

    def test_no_args_exits_2_with_usage_on_stderr(self):
        result = self._run()
        assert result.returncode == 2
        assert "usage" in result.stderr

    def test_help_exits_0(self):
        result = self._run("--help")
        assert result.returncode == 0
        assert "ingest" in result.stdout
        assert "retrieve" in result.stdout

    def test_unknown_command_exits_2(self):
        result = self._run("frobnicate")
        assert result.returncode == 2
        assert "frobnicate" in result.stderr

    def test_ingest_help_shows_pipeline_options(self):
        result = self._run("ingest", "--help")
        assert result.returncode == 0
        assert "RAG Chunking Pipeline" in result.stdout
        assert "--documents" in result.stdout
        assert "--config" in result.stdout

    def test_retrieve_help_shows_console_options(self):
        result = self._run("retrieve", "--help")
        assert result.returncode == 0
        assert "RAG Retrieval Console" in result.stdout
        assert "--config" in result.stdout
