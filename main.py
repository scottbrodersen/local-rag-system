"""Top-level CLI for the RAG system.

Dispatches to the two workflow entry points based on the first
argument::

    python main.py ingest [options]     # Part 1: chunk PDFs and HTML documents -> embed -> Qdrant
    python main.py retrieve [options]   # Part 2: interactive Q&A console

Every argument after the command name is forwarded verbatim to the
sub-package entry point (``rag_system.ingest.pipeline.main`` /
``rag_system.retrieve.console.main``), so each command keeps its own
options and ``--help`` output::

    python main.py ingest --documents ./data/*.pdf -v
    python main.py retrieve --config /path/to/config.yaml

The sub-packages remain independently runnable as before
(``python -m rag_system.ingest.pipeline``,
``python -m rag_system.retrieve.console``); this module is a thin
dispatcher in front of them, not a re-implementation of their CLIs.

Sub-modules are imported lazily inside :func:`main` so that
``python main.py ingest`` never loads retrieval-only dependencies and
vice versa.

Exit codes: ``0`` on success (and for ``--help``), ``2`` on usage
errors (missing or unknown command).
"""

from __future__ import annotations

import sys
from collections.abc import Sequence

#: Commands the dispatcher knows about (also the help display order).
COMMANDS = ("ingest", "retrieve")

#: One-line description per command, used in the usage text.
COMMAND_DESCRIPTIONS = {
    "ingest": "Chunk PDFs and HTML documents and store them in Qdrant",
    "retrieve": "Interactive Q&A console over ingested documents",
}

USAGE = """\
usage: main.py <command> [command options]

RAG system — ingest documents and query them.

commands:
  ingest      Chunk PDFs and HTML documents and store them in Qdrant
  retrieve    Interactive Q&A console over ingested documents

options:
  -h, --help  show this help message and exit

Run 'main.py <command> --help' for command-specific options.
"""


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch to the requested workflow.

    Parameters
    ----------
    argv :
        Arguments after the program name.  ``None`` means use
        ``sys.argv[1:]``.

    Returns
    -------
    int
        Process exit code: ``0`` when the command ran (or ``--help``
        was shown), ``2`` on usage errors (no command, unknown
        command).  Argument-parse errors inside a sub-command exit
        through argparse itself.
    """
    if argv is None:
        argv = sys.argv[1:]
    argv = list(argv)

    if not argv:
        print(USAGE, file=sys.stderr)
        return 2

    command, rest = argv[0], argv[1:]

    if command in ("-h", "--help"):
        print(USAGE)
        return 0

    if command == "ingest":
        # Lazy import: loading the ingest workflow must not pull in
        # retrieval-only dependencies (and vice versa).
        from rag_system.ingest.pipeline import main as ingest_main

        ingest_main(rest)
        return 0

    if command == "retrieve":
        from rag_system.retrieve.console import main as retrieve_main

        retrieve_main(rest)
        return 0

    print(f"main.py: unknown command {command!r}", file=sys.stderr)
    print(USAGE, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
