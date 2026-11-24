"""Tests for the interactive console.

All tests are unit tests: the agent is a scripted stand-in (no Qdrant,
no LLM, no network), output is captured in an in-memory buffer, and
``builtins.input`` is monkeypatched to feed the session a fixed
sequence of lines.
"""

from __future__ import annotations

import io
import logging
import time
from typing import Any

import pytest

from rag_system.config import (
    Config,
    ContextConfig,
    EmbeddingConfig,
    LLMConfig,
    QdrantConfig,
    RetrievalConfig,
    SearchConfig,
)
from rag_system.retrieve import console as console_module
from rag_system.retrieve.agent.answer_generator import (
    LLM_UNAVAILABLE_MESSAGE,
    AnswerResponse,
)
from rag_system.retrieve.console import Console, parse_args
from rag_system.retrieve.search.errors import EmbeddingError, VectorStoreError

# The spinner line ("⠋ Processing...") is 15 characters wide.
_CLEAR = "\r" + " " * 15 + "\r"


# ----------------------------------------------------------------------
# Fakes
# ----------------------------------------------------------------------


class FakeConversation:
    """Scripted stand-in for :class:`Conversation`."""

    def __init__(self) -> None:
        self.turns: list[dict[str, str]] = []
        self.clear_calls = 0

    def clear(self) -> None:
        self.clear_calls += 1
        self.turns = []

    def get_turn_count(self) -> int:
        return len(self.turns)

    def add_turn(self, role: str, content: str) -> None:
        self.turns.append({"role": role, "content": content})


class FakeAgent:
    """Scripted stand-in for :class:`AnswerAgent` (no search, no LLM).

    *responses* / *errors* are consumed one per ``answer`` call (a
    default response is returned once *responses* is exhausted).
    """

    def __init__(
        self,
        responses: list[AnswerResponse] | None = None,
        errors: list[Exception] | None = None,
    ) -> None:
        self._conversation = FakeConversation()
        self._responses = list(responses or [])
        self._errors = list(errors or [])
        self.questions: list[str] = []

    @property
    def conversation(self) -> FakeConversation:
        return self._conversation

    def answer(self, question: str) -> AnswerResponse:
        self.questions.append(question)
        if self._errors:
            raise self._errors.pop(0)
        if self._responses:
            return self._responses.pop(0)
        return AnswerResponse(answer="default answer")


class SlowAgent(FakeAgent):
    """Agent that sleeps while answering (exercises the spinner)."""

    def __init__(self, delay: float, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._delay = delay

    def answer(self, question: str) -> AnswerResponse:
        time.sleep(self._delay)
        return super().answer(question)


class FakeStreamingAgent(FakeAgent):
    """Agent that also exposes ``answer_stream`` (the streaming contract).

    The stream yields the *chunks* in order, then *final* (an
    :class:`AnswerResponse`) when given.
    """

    def __init__(
        self,
        chunks: list[str] | None = None,
        final: AnswerResponse | None = None,
        error: Exception | None = None,
    ) -> None:
        super().__init__()
        self._chunks = list(chunks or [])
        self._final = final
        self._error = error

    def answer_stream(self, question: str):
        self.questions.append(question)
        if self._error is not None:
            raise self._error
        yield from self._chunks
        if self._final is not None:
            yield self._final


class RaisingStreamAgent(FakeStreamingAgent):
    """Streaming agent whose generator raises partway through."""

    def __init__(self, chunks: list[str], error: Exception) -> None:
        super().__init__(chunks=chunks)
        self._mid_error = error

    def answer_stream(self, question: str):
        self.questions.append(question)
        yield from self._chunks
        raise self._mid_error


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def _config(**overrides: Any) -> RetrievalConfig:
    kwargs: dict[str, Any] = {
        "llm": LLMConfig(api_url="http://fake-llm:9931/v1", model="test-chat-model"),
        "search": SearchConfig(),
        "context": ContextConfig(
            max_history_turns=20,
            compaction_threshold=0.8,
            compaction_keep_recent=5,
        ),
    }
    kwargs.update(overrides)
    return RetrievalConfig(**kwargs)


def _response(
    answer: str = "The answer.",
    sources: list[dict] | None = None,
    degraded: bool = False,
) -> AnswerResponse:
    return AnswerResponse(answer=answer, sources=list(sources or []), degraded=degraded)


def _console(agent: Any, stream: io.StringIO | None = None, **kwargs: Any) -> Console:
    return Console(
        agent,
        _config(),
        stream=stream or io.StringIO(),
        thinking_interval=0.0,
        **kwargs,
    )


def _feed_input(monkeypatch: pytest.MonkeyPatch, values: list[str]) -> list[str]:
    """Replace ``builtins.input`` with a scripted source of lines.

    Returns the list of prompt strings the console requested.  Raises
    ``EOFError`` once *values* is exhausted.
    """
    prompts: list[str] = []

    def fake_input(prompt: str = "") -> str:
        prompts.append(prompt)
        if not values:
            raise EOFError
        return values.pop(0)

    monkeypatch.setattr("builtins.input", fake_input)
    return prompts


# ----------------------------------------------------------------------
# Construction
# ----------------------------------------------------------------------


class TestConstruction:
    def test_session_id_is_eight_chars(self) -> None:
        console = _console(FakeAgent())
        assert len(console._session_id) == 8

    def test_session_ids_are_unique(self) -> None:
        first = _console(FakeAgent())._session_id
        second = _console(FakeAgent())._session_id
        assert first != second

    def test_agent_and_config_are_stored(self) -> None:
        agent = FakeAgent()
        config = _config()
        console = Console(agent, config)
        assert console._agent is agent
        assert console._config is config


# ----------------------------------------------------------------------
# Session loop
# ----------------------------------------------------------------------


class TestRunLoop:
    def test_welcome_and_goodbye_are_printed(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = io.StringIO()
        console = _console(FakeAgent(), stream=stream)
        _feed_input(monkeypatch, [])
        console.run()
        out = stream.getvalue()
        assert "RAG Retrieval Console" in out
        assert console._session_id in out
        assert "Goodbye." in out

    def test_prompt_shows_session_id_and_indicator(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        console = _console(FakeAgent(), stream=io.StringIO())
        prompts = _feed_input(monkeypatch, ["/quit"])
        console.run()
        assert prompts[0] == f"\n{console._session_id} ❯ "

    def test_question_is_passed_to_agent_and_answer_printed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = io.StringIO()
        agent = FakeAgent(responses=[_response("Paris is the capital.")])
        console = _console(agent, stream=stream)
        _feed_input(monkeypatch, ["What is the capital of France?", "/quit"])
        console.run()
        assert agent.questions == ["What is the capital of France?"]
        assert "Paris is the capital." in stream.getvalue()

    def test_blank_input_is_ignored(self, monkeypatch: pytest.MonkeyPatch) -> None:
        agent = FakeAgent(responses=[_response("A")])
        console = _console(agent, stream=io.StringIO())
        _feed_input(monkeypatch, ["", "   ", "Q?", "/quit"])
        console.run()
        assert agent.questions == ["Q?"]

    def test_clear_command_resets_conversation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = io.StringIO()
        agent = FakeAgent()
        agent.conversation.add_turn("user", "hi")
        console = _console(agent, stream=stream)
        _feed_input(monkeypatch, ["/clear", "/quit"])
        console.run()
        assert agent.conversation.clear_calls == 1
        assert agent.conversation.get_turn_count() == 0
        assert "Session cleared." in stream.getvalue()
        assert agent.questions == []

    def test_status_command_prints_session_info(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = io.StringIO()
        agent = FakeAgent()
        agent.conversation.add_turn("user", "q")
        agent.conversation.add_turn("assistant", "a")
        console = _console(agent, stream=stream)
        _feed_input(monkeypatch, ["/status", "/quit"])
        console.run()
        out = stream.getvalue()
        assert f"Session: {console._session_id}" in out
        assert "Model: test-chat-model" in out
        assert "Turns: 2" in out
        assert agent.questions == []

    def test_quit_command_ends_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = io.StringIO()
        console = _console(FakeAgent(), stream=stream)
        prompts = _feed_input(monkeypatch, ["/quit"])
        console.run()
        assert len(prompts) == 1
        assert "Goodbye." in stream.getvalue()

    def test_eof_ends_session(self, monkeypatch: pytest.MonkeyPatch) -> None:
        stream = io.StringIO()
        console = _console(FakeAgent(), stream=stream)
        _feed_input(monkeypatch, [])
        console.run()
        assert "Goodbye." in stream.getvalue()

    def test_keyboard_interrupt_ends_session(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = io.StringIO()
        console = _console(FakeAgent(), stream=stream)

        def fake_input(prompt: str = "") -> str:
            raise KeyboardInterrupt

        monkeypatch.setattr("builtins.input", fake_input)
        console.run()
        assert "Goodbye." in stream.getvalue()

    def test_error_is_shown_and_session_continues(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = io.StringIO()
        agent = FakeAgent(errors=[RuntimeError("boom")], responses=[_response("fine")])
        console = _console(agent, stream=stream)
        _feed_input(monkeypatch, ["Q1", "Q2", "/quit"])
        console.run()
        assert agent.questions == ["Q1", "Q2"]
        out = stream.getvalue()
        assert "[Error] boom" in out
        assert "fine" in out
        assert "Goodbye." in out

    def test_interrupt_during_question_ends_session_gracefully(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        stream = io.StringIO()

        class InterruptingAgent(FakeAgent):
            def answer(self, question: str) -> AnswerResponse:
                self.questions.append(question)
                raise KeyboardInterrupt

        agent = InterruptingAgent()
        console = _console(agent, stream=stream)
        _feed_input(monkeypatch, ["Q1", "/quit"])
        console.run()
        assert agent.questions == ["Q1"]
        assert "Goodbye." in stream.getvalue()


# ----------------------------------------------------------------------
# Question processing
# ----------------------------------------------------------------------


class TestProcessQuestion:
    def test_thinking_indicator_is_shown_and_cleared(self) -> None:
        stream = io.StringIO()
        console = _console(FakeAgent(responses=[_response("The answer.")]), stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        # The spinner line is cleared and the answer follows on a clean line.
        assert out.endswith(_CLEAR + "The answer.\n")
        assert console._spinner_thread is None

    def test_spinner_animates_while_agent_is_slow(self) -> None:
        stream = io.StringIO()
        console = Console(
            SlowAgent(delay=0.3),
            _config(),
            stream=stream,
            thinking_interval=0.05,
        )
        console._process_question("Q?")
        out = stream.getvalue()
        assert "⠋ Processing..." in out
        assert out.count("Processing...") >= 2
        assert out.endswith(_CLEAR + "default answer\n")
        assert console._spinner_thread is None

    def test_hide_thinking_without_show_is_a_noop(self) -> None:
        stream = io.StringIO()
        console = _console(FakeAgent(), stream=stream)
        console._hide_thinking()
        assert stream.getvalue() == ""

    def test_answer_printed_with_grouped_sources(self) -> None:
        stream = io.StringIO()
        sources = [
            {"file_path": "climate.pdf", "page_number": 5, "confidence": 0.9},
            {"file_path": "climate.pdf", "page_number": 12, "confidence": 0.8},
            {"file_path": "emissions.pdf", "page_number": 3, "confidence": 0.7},
        ]
        console = _console(
            FakeAgent(responses=[_response("The findings.", sources)]), stream=stream
        )
        console._process_question("Q?")
        out = stream.getvalue()
        assert "The findings." in out
        assert "Sources: climate.pdf (pages 5, 12), emissions.pdf (page 3)" in out

    def test_sources_pages_are_sorted_and_deduplicated(self) -> None:
        stream = io.StringIO()
        sources = [
            {"file_path": "a.pdf", "page_number": 7, "confidence": 0.9},
            {"file_path": "a.pdf", "page_number": 2, "confidence": 0.8},
            {"file_path": "a.pdf", "page_number": 7, "confidence": 0.7},
        ]
        console = _console(
            FakeAgent(responses=[_response("A.", sources)]), stream=stream
        )
        console._process_question("Q?")
        assert "Sources: a.pdf (pages 2, 7)" in stream.getvalue()

    def test_no_sources_line_for_fallback_response(self) -> None:
        stream = io.StringIO()
        console = _console(
            FakeAgent(responses=[_response("I don't have information about that.")]),
            stream=stream,
        )
        console._process_question("Q?")
        out = stream.getvalue()
        assert "I don't have information about that." in out
        assert "Sources:" not in out

    def test_vector_store_error_is_user_friendly(self) -> None:
        stream = io.StringIO()
        agent = FakeAgent(errors=[VectorStoreError("dense", RuntimeError("collection missing"))])
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert "[Error] Vector store unavailable" in out
        assert "collection missing" not in out

    def test_embedding_error_is_user_friendly(self) -> None:
        stream = io.StringIO()
        agent = FakeAgent(errors=[EmbeddingError("cannot embed")])
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        assert "[Error] Embedding service unavailable" in stream.getvalue()

    def test_generic_error_shows_exception_message(self) -> None:
        stream = io.StringIO()
        agent = FakeAgent(errors=[RuntimeError("boom")])
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        assert "[Error] boom" in stream.getvalue()

    def test_error_is_logged(self, caplog: pytest.LogCaptureFixture) -> None:
        agent = FakeAgent(errors=[RuntimeError("boom")])
        console = _console(agent, stream=io.StringIO())
        with caplog.at_level(logging.ERROR, logger="rag_system.retrieve.console"):
            console._process_question("Q?")
        assert any("Error answering question" in record.message for record in caplog.records)
        assert any(record.exc_info is not None for record in caplog.records)


# ----------------------------------------------------------------------
# Streaming (agent.answer_stream contract)
# ----------------------------------------------------------------------


class TestStreaming:
    def test_chunks_are_printed_as_they_arrive(self) -> None:
        stream = io.StringIO()
        agent = FakeStreamingAgent(
            chunks=["Hel", "lo", " world"],
            final=_response(
                "Hello world",
                sources=[{"file_path": "a.pdf", "page_number": 1, "confidence": 0.9}],
            ),
        )
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert "Hello world" in out
        # Chunks are printed before the citations.
        assert out.index("Hello world") < out.index("Sources: a.pdf (page 1)")
        # The answer text is not printed a second time.
        assert out.count("Hello world") == 1

    def test_chunks_arrive_in_order(self) -> None:
        stream = io.StringIO()
        agent = FakeStreamingAgent(chunks=["1", "2", "3"], final=_response("123"))
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        assert "123" in stream.getvalue()

    def test_spinner_is_hidden_before_first_chunk(self) -> None:
        stream = io.StringIO()
        agent = FakeStreamingAgent(chunks=["x", "y"], final=_response("xy"))
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        # Spinner line is cleared, newline, then the chunks.
        assert out.index(_CLEAR) < out.index("xy")
        assert console._spinner_thread is None

    def test_stream_with_only_final_response_prints_answer_whole(self) -> None:
        stream = io.StringIO()
        agent = FakeStreamingAgent(
            final=_response(
                "Fallback text.",
                sources=[{"file_path": "b.pdf", "page_number": 9, "confidence": 0.5}],
            )
        )
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert out.endswith("Fallback text.\nSources: b.pdf (page 9)\n")

    def test_stream_without_final_response_prints_no_sources(self) -> None:
        stream = io.StringIO()
        agent = FakeStreamingAgent(chunks=["orphan text"])
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert "orphan text" in out
        assert "Sources:" not in out

    def test_mid_stream_failure_surfaces_warning(self) -> None:
        # The LLM fails after some chunks have been printed: the final
        # response is the degraded unavailable fallback (no sources).
        stream = io.StringIO()
        agent = FakeStreamingAgent(
            chunks=["The capital of France is P"],
            final=_response(LLM_UNAVAILABLE_MESSAGE, degraded=True),
        )
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        # The partial text is printed...
        assert "The capital of France is P" in out
        # ...and the failure is surfaced instead of being silent.
        assert f"[warning] {LLM_UNAVAILABLE_MESSAGE}" in out
        assert "Sources:" not in out
        assert console._spinner_thread is None

    def test_completed_streamed_answer_shows_no_warning(self) -> None:
        stream = io.StringIO()
        agent = FakeStreamingAgent(
            chunks=["Hel", "lo"],
            final=_response(
                "Hello",
                sources=[{"file_path": "a.pdf", "page_number": 1, "confidence": 0.9}],
            ),
        )
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert "Hello" in out
        assert "Sources: a.pdf (page 1)" in out
        assert "[warning]" not in out

    def test_degraded_fallback_without_chunks_printed_whole(self) -> None:
        # No chunks were streamed (e.g. empty completion), so the
        # fallback message is printed in one piece — no warning prefix.
        stream = io.StringIO()
        agent = FakeStreamingAgent(final=_response(LLM_UNAVAILABLE_MESSAGE, degraded=True))
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert f"{LLM_UNAVAILABLE_MESSAGE}\n" in out
        assert "[warning]" not in out
        assert "Sources:" not in out

    def test_error_raised_mid_stream_is_handled(self) -> None:
        stream = io.StringIO()
        agent = RaisingStreamAgent(
            chunks=["partial"], error=VectorStoreError("dense", RuntimeError("down"))
        )
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        out = stream.getvalue()
        assert "partial" in out
        assert "[Error] Vector store unavailable" in out
        assert "Sources:" not in out
        assert console._spinner_thread is None

    def test_non_streaming_agent_uses_answer(self) -> None:
        stream = io.StringIO()
        agent = FakeAgent(responses=[_response("Whole answer.")])
        console = _console(agent, stream=stream)
        console._process_question("Q?")
        assert agent.questions == ["Q?"]
        assert "Whole answer." in stream.getvalue()


# ----------------------------------------------------------------------
# CLI argument parsing
# ----------------------------------------------------------------------


class TestParseArgs:
    """Tests for parse_args (the CLI surface of main())."""

    def test_default_config_is_none(self) -> None:
        args = parse_args([])
        assert args.config is None

    def test_config_path(self) -> None:
        args = parse_args(["--config", "/path/to/config.yaml"])
        assert args.config == "/path/to/config.yaml"

    def test_help_lists_config_option(self, capsys: pytest.CaptureFixture[str]) -> None:
        with pytest.raises(SystemExit):
            parse_args(["--help"])
        captured = capsys.readouterr()
        assert "RAG Retrieval Console" in captured.out
        assert "--config" in captured.out


# ----------------------------------------------------------------------
# main() wiring
# ----------------------------------------------------------------------


class TestMain:
    def test_main_wires_components_and_runs(self, monkeypatch: pytest.MonkeyPatch) -> None:
        config = Config()
        created: dict[str, Any] = {}
        instances: dict[str, Any] = {}

        class FakeStore:
            def __init__(self, **kwargs: Any) -> None:
                created["store"] = kwargs
                instances["store"] = self

            def create_or_load_collection(self) -> None:
                created["collection_loaded"] = True

        class FakeEmbedder:
            def __init__(self, **kwargs: Any) -> None:
                created["embedder"] = kwargs
                instances["embedder"] = self

        class FakeAgentClass:
            def __init__(self, **kwargs: Any) -> None:
                created["agent"] = kwargs
                instances["agent"] = self

        run_calls: list[int] = []

        class FakeConsole:
            def __init__(self, agent: Any, config: Any, **kwargs: Any) -> None:
                created["console"] = {"agent": agent, "config": config}

            def run(self) -> None:
                run_calls.append(1)

        monkeypatch.setattr(console_module, "Config", lambda: config)
        monkeypatch.setattr(console_module, "QdrantStore", FakeStore)
        monkeypatch.setattr(console_module, "Embedder", FakeEmbedder)
        monkeypatch.setattr(console_module, "AnswerAgent", FakeAgentClass)
        monkeypatch.setattr(console_module, "Console", FakeConsole)

        console_module.main([])

        assert created["store"]["storage_path"] == config.qdrant.storage_path
        assert created["store"]["collection_name"] == config.qdrant.collection_name
        assert created["store"]["vector_size"] == config.qdrant.vector_size
        assert created["store"]["distance"] == config.qdrant.distance
        assert created["store"]["sparse"] == config.embedding.sparse
        assert created["collection_loaded"] is True
        assert created["embedder"]["api_url"] == config.embedding.api_url
        assert created["embedder"]["model"] == config.embedding.model
        assert created["agent"]["store"] is instances["store"]
        assert created["agent"]["embedder"] is instances["embedder"]
        assert created["agent"]["config"] is config.retrieve
        assert created["console"]["agent"] is instances["agent"]
        assert created["console"]["config"] is config.retrieve
        assert run_calls == [1]

    def _run_main(
        self,
        monkeypatch: pytest.MonkeyPatch,
        config: Config,
        argv: list[str] | None = None,
        config_loader: Any = None,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """Run ``main()`` with faked collaborators; return (created, instances).

        ``created`` maps component name to the kwargs it was constructed
        with; ``instances`` maps name to the constructed object.  The
        ``LLMReranker`` and ``OpenAI`` constructors are faked too, so
        the reranker wiring can be inspected without a network.

        ``argv`` is passed through to ``main()`` (default: no CLI args,
        i.e. the default config).  ``config_loader`` replaces the
        ``Config`` symbol in the module (default: a callable returning
        *config*).
        """
        created: dict[str, Any] = {}
        instances: dict[str, Any] = {}

        class FakeStore:
            def __init__(self, **kwargs: Any) -> None:
                created["store"] = kwargs
                instances["store"] = self

            def create_or_load_collection(self) -> None:
                created["collection_loaded"] = True

        class FakeEmbedder:
            def __init__(self, **kwargs: Any) -> None:
                created["embedder"] = kwargs
                instances["embedder"] = self

        class FakeAgentClass:
            def __init__(self, **kwargs: Any) -> None:
                created["agent"] = kwargs
                instances["agent"] = self

        class FakeReranker:
            def __init__(self, **kwargs: Any) -> None:
                created["reranker"] = kwargs
                instances["reranker"] = self

        class FakeOpenAI:
            def __init__(self, **kwargs: Any) -> None:
                created["openai"] = kwargs
                instances["openai"] = self

        class FakeConsole:
            def __init__(self, agent: Any, config: Any, **kwargs: Any) -> None:
                created["console"] = {"agent": agent, "config": config}

            def run(self) -> None:
                pass

        monkeypatch.setattr(
            console_module,
            "Config",
            config_loader if config_loader is not None else (lambda: config),
        )
        monkeypatch.setattr(console_module, "QdrantStore", FakeStore)
        monkeypatch.setattr(console_module, "Embedder", FakeEmbedder)
        monkeypatch.setattr(console_module, "AnswerAgent", FakeAgentClass)
        monkeypatch.setattr(console_module, "LLMReranker", FakeReranker)
        monkeypatch.setattr(console_module, "OpenAI", FakeOpenAI)
        monkeypatch.setattr(console_module, "Console", FakeConsole)

        console_module.main([] if argv is None else argv)
        return created, instances

    def test_main_wires_reranker_when_rerank_enabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        config = Config(retrieve=RetrievalConfig(search=SearchConfig(rerank=True)))
        created, instances = self._run_main(monkeypatch, config)

        # A reranker is constructed and handed to the agent.
        assert "reranker" in created
        assert created["agent"]["reranker"] is instances["reranker"]
        # It is configured with the chat model settings and search config.
        assert created["reranker"]["model"] == config.retrieve.llm.model
        assert created["reranker"]["config"] is config.retrieve.search
        # Its client points at the configured LLM endpoint.
        assert created["openai"]["base_url"] == config.retrieve.llm.api_url

    def test_main_no_reranker_when_rerank_disabled(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # Config() loads config.yaml, which sets rerank: false.
        config = Config()
        assert config.retrieve.search.rerank is False
        created, _ = self._run_main(monkeypatch, config)

        # No reranker is constructed and the agent gets None.
        assert "reranker" not in created
        assert created["agent"]["reranker"] is None
        # No chat client is created for re-ranking either.
        assert "openai" not in created

    # ------------------------------------------------------------------
    # --config flag
    # ------------------------------------------------------------------

    def _config_loader(self, default: Config, custom: Config) -> Any:
        """Fake ``Config`` symbol recording which loading path main() used."""

        class FakeConfigLoader:
            def __init__(self) -> None:
                self.call_count = 0
                self.from_file_calls: list[Any] = []

            def __call__(self) -> Config:
                self.call_count += 1
                return default

            def from_file(self, path: Any) -> Config:
                self.from_file_calls.append(path)
                return custom

        return FakeConfigLoader()

    def test_main_config_flag_loads_config_from_file(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path
    ) -> None:
        """--config must load the given file via Config.from_file and drive the wiring."""
        config_path = tmp_path / "custom.yaml"
        custom = Config(
            qdrant=QdrantConfig(
                storage_path="/custom/qdrant",
                collection_name="custom_collection",
                vector_size=512,
                distance="DotProduct",
            ),
            embedding=EmbeddingConfig(
                api_url="http://custom-embed:9931/v1",
                model="custom-embed-model",
            ),
            retrieve=RetrievalConfig(
                llm=LLMConfig(
                    api_url="http://custom-llm:9931/v1",
                    model="custom-chat-model",
                )
            ),
        )
        loader = self._config_loader(Config(), custom)
        created, _ = self._run_main(
            monkeypatch,
            Config(),
            argv=["--config", str(config_path)],
            config_loader=loader,
        )

        # The custom file is loaded via from_file; the default is not used.
        assert loader.from_file_calls == [str(config_path)]
        assert loader.call_count == 0
        # Every component is wired from the custom config.
        assert created["store"]["storage_path"] == custom.qdrant.storage_path
        assert created["store"]["collection_name"] == custom.qdrant.collection_name
        assert created["store"]["vector_size"] == custom.qdrant.vector_size
        assert created["store"]["distance"] == custom.qdrant.distance
        assert created["embedder"]["api_url"] == custom.embedding.api_url
        assert created["embedder"]["model"] == custom.embedding.model
        assert created["agent"]["config"] is custom.retrieve
        assert created["console"]["config"] is custom.retrieve

    def test_main_without_config_flag_uses_default_config(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Without --config, Config() must be used and from_file never called."""
        config = Config()
        sentinel = Config(retrieve=RetrievalConfig(llm=LLMConfig(model="sentinel")))
        loader = self._config_loader(config, sentinel)
        created, _ = self._run_main(monkeypatch, config, config_loader=loader)

        assert loader.call_count == 1
        assert loader.from_file_calls == []
        # Components are wired from the default config, not the sentinel.
        assert created["store"]["storage_path"] == config.qdrant.storage_path
        assert created["console"]["config"] is config.retrieve

    def test_main_missing_config_file_raises(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """A --config path that does not exist must fail fast."""
        config = Config()

        class RaisingConfigLoader:
            def __call__(self) -> Config:
                return config

            def from_file(self, path: Any) -> Config:
                raise FileNotFoundError(f"No such file: {path}")

        with pytest.raises(FileNotFoundError, match="config.yaml"):
            self._run_main(
                monkeypatch,
                config,
                argv=["--config", "/nonexistent/config.yaml"],
                config_loader=RaisingConfigLoader(),
            )


# ----------------------------------------------------------------------
# Package exports
# ----------------------------------------------------------------------


class TestPackageExports:
    def test_retrieve_package_reexports_console(self) -> None:
        import rag_system.retrieve as retrieve_pkg

        assert retrieve_pkg.Console is Console
