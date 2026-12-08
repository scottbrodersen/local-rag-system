"""Interactive console for the RAG answer agent.

:class:`Console` is the user-facing front end of the retrieval
workflow.  It runs an interactive session:

- prompts for questions with a ``<session-id> ❯ `` indicator;
- shows a spinner ("Processing...") while the agent works;
- prints the answer followed by a grouped ``Sources:`` line
  (``file.pdf (pages 3, 5), other.pdf (page 2)``);
- supports the commands ``/clear`` (reset the conversation),
  ``/status`` (session info), and ``/quit`` (exit);
- exits gracefully on ``/quit``, ``Ctrl+C``, or EOF;
- catches every error while answering, logs it, shows a
  user-friendly message, and continues the session.

**Streaming.**  If the agent exposes an ``answer_stream(question)``
method, the console uses it instead of
``answer()``: the stream must yield text chunks (``str``) as they
arrive and yield the final :class:`AnswerResponse` as its last item.
Each chunk is printed as it arrives; the final response supplies the
citations (the answer text itself is not printed a second time).
Agents without ``answer_stream`` are answered through ``answer()`` and
printed in one piece (the :class:`AnswerAgent` has exposed
``answer_stream``).

**Error mapping**:

- :class:`VectorStoreError` → "Vector store unavailable" (Qdrant is
  down or the collection is missing);
- :class:`EmbeddingError` → "Embedding service unavailable";
- anything else → the exception's message.

:func:`main` wires the console up from a config file (``--config``
path, defaulting to ``config.yaml``: Qdrant store, embedder,
:class:`AnswerAgent`) and runs the session; the top-level
``main.py`` dispatches ``python main.py retrieve`` here.
"""

from __future__ import annotations

import argparse
import itertools
import logging
import sys
import threading
import uuid
from collections.abc import Sequence
from typing import TextIO

from openai import OpenAI

from rag_system.config import Config, RetrievalConfig
from rag_system.ingest.embedding.embedder import Embedder
from rag_system.ingest.storage.qdrant_store import QdrantStore
from rag_system.retrieve.agent.answer_generator import AnswerAgent, AnswerResponse
from rag_system.retrieve.search.errors import EmbeddingError, VectorStoreError
from rag_system.retrieve.search.reranker import LLMReranker

logger = logging.getLogger(__name__)

#: Prompt indicator shown before each question.
PROMPT_INDICATOR = "❯ "

#: Spinner frames for the thinking indicator.
SPINNER_FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")

#: Text shown next to the spinner while the agent processes.
THINKING_TEXT = "Processing..."

#: Commands the console understands.
CLEAR_COMMAND = "/clear"
STATUS_COMMAND = "/status"
QUIT_COMMAND = "/quit"


class Console:
    """Interactive console for the RAG agent.

    Args:
        agent: The answer agent — anything with a ``conversation``
            attribute and an ``answer(question)`` method.  An
            ``answer_stream(question)`` method is used when present —
            see the module docstring for the stream contract.
        config: Retrieval settings (model name, context settings).
        stream: Output stream (defaults to ``sys.stdout``; inject a
            buffer in tests).
        thinking_interval: Seconds between spinner frames (defaults to
            0.1).  ``<= 0`` renders a single frame and then waits,
            which makes the animation deterministic in tests.
    """

    def __init__(
        self,
        agent: AnswerAgent,
        config: RetrievalConfig,
        stream: TextIO = sys.stdout,
        thinking_interval: float = 0.1,
    ) -> None:
        self._agent = agent
        self._config = config
        self._stream = stream
        self._thinking_interval = thinking_interval
        self._session_id = str(uuid.uuid4())[:8]
        self._stop_spinner = threading.Event()
        self._spinner_thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Session loop
    # ------------------------------------------------------------------

    def run(self) -> None:
        """Start the interactive session.

        Runs until the user types ``/quit``, presses ``Ctrl+C``, or
        the input stream reaches EOF.
        """
        self._print_welcome()
        logger.info(
            "Console session %s started (model %s)",
            self._session_id,
            self._config.llm.model,
        )

        while True:
            try:
                user_input = input(f"\n{self._session_id} {PROMPT_INDICATOR}").strip()
            except (EOFError, KeyboardInterrupt):
                self._print_goodbye()
                break

            if not user_input:
                continue
            if user_input == CLEAR_COMMAND:
                self._agent.conversation.clear()
                logger.info("Console session %s cleared", self._session_id)
                self._print("Session cleared.")
                continue
            if user_input == STATUS_COMMAND:
                self._print_status()
                continue
            if user_input == QUIT_COMMAND:
                self._print_goodbye()
                break

            try:
                self._process_question(user_input)
            except KeyboardInterrupt:
                # Ctrl+C while the agent is working — exit gracefully.
                self._print_goodbye()
                break

    # ------------------------------------------------------------------
    # Question processing
    # ------------------------------------------------------------------

    def _process_question(self, question: str) -> None:
        """Show the thinking indicator, call the agent, print the result.

        Every exception is caught and turned into a user-friendly
        message so the session always continues.
        """
        self._show_thinking()
        try:
            if hasattr(self._agent, "answer_stream"):
                self._print_streamed_answer(question)
            else:
                response = self._agent.answer(question)
                self._hide_thinking()
                self._print_answer(response)
        except Exception as exc:  # noqa: BLE001 - intentional catch-all: keep the REPL session alive on any error
            self._hide_thinking()
            self._handle_error(question, exc)

    def _print_streamed_answer(self, question: str) -> None:
        """Consume ``agent.answer_stream(question)`` and print as it goes.

        Contract: the stream yields text chunks (``str``) as they
        arrive, then the final :class:`AnswerResponse`.  The spinner is
        hidden before the first chunk is printed.  If no chunks arrive
        (e.g. a fallback response), the answer is printed in one piece
        instead.

        If chunks were already printed and the final response is
        degraded (the LLM failed mid-stream), a warning line with the
        fallback message is printed so the user sees the answer is
        truncated rather than silently accepting it as final.
        """
        response: AnswerResponse | None = None
        streamed = False
        for item in self._agent.answer_stream(question):
            if isinstance(item, AnswerResponse):
                response = item
                break
            if not streamed:
                self._hide_thinking()
                self._newline()
                streamed = True
            self._write(item)

        self._hide_thinking()
        if response is None:
            if streamed:
                self._newline()
            return
        if not streamed:
            # No text chunks were streamed — print the answer whole.
            self._print_answer(response)
        else:
            # The answer text was already printed chunk by chunk.
            self._newline()
            if response.degraded:
                # The LLM failed mid-stream: the text above is a
                # truncated answer — surface the fallback message.
                self._print(f"[warning] {response.answer}")
            self._print_sources(response.sources)

    def _handle_error(self, question: str, exc: Exception) -> None:
        """Log the error and print a user-friendly message."""
        if isinstance(exc, VectorStoreError):
            message = "[Error] Vector store unavailable — is the Qdrant store running and the collection present?"
        elif isinstance(exc, EmbeddingError):
            message = "[Error] Embedding service unavailable — is the embedding server running?"
        else:
            message = f"[Error] {exc}"
        logger.error("Error answering question %r: %s", question, exc, exc_info=exc)
        self._print(message)

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _print_answer(self, response: AnswerResponse) -> None:
        """Print the answer text followed by a grouped Sources line."""
        self._print(response.answer)
        self._print_sources(response.sources)

    def _print_sources(self, sources: list[dict]) -> None:
        """Print a ``Sources:`` line with pages grouped per file.

        Example: ``Sources: climate.pdf (pages 5, 12), emissions.pdf (page 3)``
        """
        if not sources:
            return
        pages_by_file: dict[str, set[int]] = {}
        for source in sources:
            pages_by_file.setdefault(source["file_path"], set()).add(source["page_number"])
        parts = []
        for file_path, pages in pages_by_file.items():
            ordered = sorted(pages)
            if len(ordered) == 1:
                parts.append(f"{file_path} (page {ordered[0]})")
            else:
                parts.append(f"{file_path} (pages {', '.join(str(p) for p in ordered)})")
        self._print("Sources: " + ", ".join(parts))

    def _print_status(self) -> None:
        """Print session information (turn count, model, context settings)."""
        context = self._config.context
        self._print(f"Session: {self._session_id}")
        self._print(f"Model: {self._config.llm.model}")
        self._print(f"Turns: {self._agent.conversation.get_turn_count()}")
        self._print(
            f"Context: max {context.max_history_turns} turns, "
            f"compact at {context.compaction_threshold:.0%}, "
            f"keep {context.compaction_keep_recent} recent"
        )

    def _print_welcome(self) -> None:
        """Print the welcome banner with the session id and available commands."""
        self._print("RAG Retrieval Console")
        self._print(f"Session {self._session_id} — model {self._config.llm.model}")
        self._print("Ask a question about your documents.")
        self._print("Commands: /clear (reset session), /status (session info), /quit (exit)")

    def _print_goodbye(self) -> None:
        """Print the goodbye message and log the session end."""
        logger.info("Console session %s ended", self._session_id)
        self._print("Goodbye.")

    # ------------------------------------------------------------------
    # Thinking indicator
    # ------------------------------------------------------------------

    def _show_thinking(self) -> None:
        """Start the spinner animation on a background thread."""
        self._stop_spinner.clear()
        self._spinner_thread = threading.Thread(target=self._spin, daemon=True)
        self._spinner_thread.start()

    def _spin(self) -> None:
        """Spinner loop: advance frames until :meth:`_hide_thinking`."""
        for frame in itertools.cycle(SPINNER_FRAMES):
            if self._stop_spinner.is_set():
                break
            self._write(f"\r{frame} {THINKING_TEXT}")
            if self._thinking_interval <= 0:
                # Test mode: render one frame, then wait to be stopped.
                self._stop_spinner.wait()
            else:
                self._stop_spinner.wait(self._thinking_interval)

    def _hide_thinking(self) -> None:
        """Stop the spinner (if running) and clear its line.  Idempotent."""
        self._stop_spinner.set()
        thread = self._spinner_thread
        if thread is not None:
            if thread.is_alive():
                thread.join(timeout=5.0)
            self._clear_line()
            self._spinner_thread = None

    def _clear_line(self) -> None:
        """Overwrite the spinner line so the answer starts on a clean line."""
        line = f"{SPINNER_FRAMES[0]} {THINKING_TEXT}"
        self._write("\r" + " " * len(line) + "\r")

    # ------------------------------------------------------------------
    # Stream helpers
    # ------------------------------------------------------------------

    def _write(self, text: str) -> None:
        """Write text to the output stream and flush immediately."""
        self._stream.write(text)
        self._stream.flush()

    def _print(self, text: str) -> None:
        """Write a line to the output stream."""
        self._write(text + "\n")

    def _newline(self) -> None:
        """Write a bare newline to the output stream."""
        self._write("\n")


# ----------------------------------------------------------------------
# Entry point
# ----------------------------------------------------------------------


def _setup_logging(verbose: bool = False) -> None:
    """Configure root logging (DEBUG with ``-v``, otherwise INFO)."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="RAG Retrieval Console — interactive Q&A over ingested documents",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Path to config.yaml (default: auto-detect in project root)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable debug logging",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> Console:
    """Build the console from a config file and run the session.

    The config file path is taken from ``--config`` (defaults to the
    auto-detected ``config.yaml``).  Wires up the Qdrant store, the
    embedder, and the :class:`AnswerAgent` (its chat client is created
    from the configured OpenAI-compatible endpoint).  When
    ``retrieve.search.rerank`` is true, an :class:`LLMReranker` is
    created and passed to the agent; otherwise the agent answers from
    the RRF ranking alone.  Then the interactive loop runs.

    Returns:
        The :class:`Console` (after the session has ended).
    """
    args = parse_args(argv)
    _setup_logging(args.verbose)

    # Load configuration
    config_path = args.config
    if config_path:
        config = Config.from_file(config_path)
    else:
        config = Config()
    store = QdrantStore(
        storage_path=config.qdrant.storage_path,
        collection_name=config.qdrant.collection_name,
        vector_size=config.qdrant.vector_size,
        distance=config.qdrant.distance,
        timeout=config.qdrant.timeout,
        sparse=config.embedding.sparse,
    )
    store.create_or_load_collection()
    embedder = Embedder(
        api_url=config.embedding.api_url,
        model=config.embedding.model,
        batch_size=config.embedding.batch_size,
        rate_limit_delay=config.embedding.rate_limit_delay,
        max_tokens_per_minute=config.embedding.max_tokens_per_minute,
    )
    reranker = None
    if config.retrieve.search.rerank:
        reranker = LLMReranker(
            client=OpenAI(api_key="not-needed", base_url=config.retrieve.llm.api_url),
            model=config.retrieve.llm.model,
            config=config.retrieve.search,
        )
    agent = AnswerAgent(
        store=store,
        config=config.retrieve,
        embedder=embedder,
        reranker=reranker,
    )
    console = Console(agent, config.retrieve)
    console.run()
    return console


if __name__ == "__main__":
    main()
