"""Tests for :class:`PromptBuilder`.

Pure unit tests: :class:`PromptBuilder` is a string function with no
I/O, so every test builds real :class:`SearchResult` fixtures and
asserts on the rendered prompt text.
"""

from __future__ import annotations

import pytest

from rag_system.config import RetrievalConfig
from rag_system.retrieve.agent.prompt_builder import (
    CHUNKS_HEADER,
    CONVERSATION_HEADER,
    QUESTION_HEADER,
    SYSTEM_INSTRUCTIONS,
    PromptBuilder,
)
from rag_system.retrieve.search.models import SearchResult

# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


def _builder() -> PromptBuilder:
    return PromptBuilder(RetrievalConfig())


def _chunk(
    chunk_id: str = "c1",
    text: str = "The capital of France is Paris.",
    file_path: str = "report.pdf",
    page_number: int = 5,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        chunk_text=text,
        file_path=file_path,
        page_number=page_number,
        rrf_score=0.1,
    )


def _turn(role: str, content: str) -> dict:
    return {"role": role, "content": content}


# ---------------------------------------------------------------------------
# format_source_citation
# ---------------------------------------------------------------------------


class TestFormatSourceCitation:
    def test_basic_format(self):
        assert PromptBuilder.format_source_citation("report.pdf", 5) == (
            "[Source: report.pdf, page 5]"
        )

    def test_page_one(self):
        assert PromptBuilder.format_source_citation("a.pdf", 1) == (
            "[Source: a.pdf, page 1]"
        )

    def test_paths_with_spaces_and_unicode(self):
        assert PromptBuilder.format_source_citation("my docs/Ünïcode.pdf", 12) == (
            "[Source: my docs/Ünïcode.pdf, page 12]"
        )

    def test_matches_citation_format_required_by_system_instructions(self):
        # The system instructions tell the LLM to cite as
        # "[Source: filename, page X]" — the builder must produce
        # exactly that shape.
        citation = PromptBuilder.format_source_citation("f.pdf", 3)
        assert citation.startswith("[Source: ")
        assert ", page " in citation
        assert citation.endswith("]")


# ---------------------------------------------------------------------------
# build_answer_prompt — system instructions
# ---------------------------------------------------------------------------


class TestAnswerPromptSystemInstructions:
    def test_prompt_starts_with_system_instructions(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "")
        assert prompt.startswith(SYSTEM_INSTRUCTIONS)

    def test_grounding_rules_present(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "")
        assert "Your ONLY source of information is the" in prompt
        assert "Do NOT use any external knowledge." in prompt
        assert "Do NOT make up information." in prompt
        assert (
            "\"I don't have enough information in the documents to answer "
            'that question."' in prompt
        )

    def test_citation_rule_present(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "")
        assert (
            "Cite your sources using the format: [Source: filename, page X]" in prompt
        )


# ---------------------------------------------------------------------------
# build_answer_prompt — retrieved chunks
# ---------------------------------------------------------------------------


class TestAnswerPromptChunks:
    def test_single_chunk_rendered_with_citation(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "")
        assert CHUNKS_HEADER in prompt
        assert "The capital of France is Paris." in prompt
        assert "[Source: report.pdf, page 5]" in prompt

    def test_citation_immediately_follows_chunk_text(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "")
        assert "The capital of France is Paris.\n[Source: report.pdf, page 5]" in prompt

    def test_chunks_preserve_input_order(self):
        chunks = [
            _chunk("a", text="alpha", file_path="a.pdf", page_number=1),
            _chunk("b", text="bravo", file_path="b.pdf", page_number=2),
            _chunk("c", text="charlie", file_path="c.pdf", page_number=3),
        ]
        prompt = _builder().build_answer_prompt("Q?", chunks, "")
        assert prompt.index("alpha") < prompt.index("bravo") < prompt.index("charlie")

    def test_chunks_separated_by_blank_line(self):
        chunks = [
            _chunk("a", text="alpha"),
            _chunk("b", text="bravo", page_number=9),
        ]
        prompt = _builder().build_answer_prompt("Q?", chunks, "")
        assert (
            "alpha\n[Source: report.pdf, page 5]\n\n"
            "bravo\n[Source: report.pdf, page 9]" in prompt
        )

    def test_multiline_chunk_text_preserved(self):
        chunks = [_chunk(text="line one\nline two")]
        prompt = _builder().build_answer_prompt("Q?", chunks, "")
        assert "line one\nline two\n[Source: report.pdf, page 5]" in prompt

    def test_empty_chunks_omits_section(self):
        prompt = _builder().build_answer_prompt("Q?", [], "")
        assert CHUNKS_HEADER not in prompt
        assert prompt.startswith(SYSTEM_INSTRUCTIONS)
        assert prompt.rstrip().endswith("Q?")

    def test_empty_chunks_and_empty_context_is_instructions_plus_question(self):
        prompt = _builder().build_answer_prompt("Q?", [], "")
        assert prompt == SYSTEM_INSTRUCTIONS + "\n\n" + QUESTION_HEADER + "\n\nQ?"


# ---------------------------------------------------------------------------
# build_answer_prompt — conversation context
# ---------------------------------------------------------------------------


class TestAnswerPromptConversation:
    def test_context_rendered_in_its_section(self):
        context = "User: hello\n\nAssistant: hi there"
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], context)
        assert f"{CONVERSATION_HEADER}\n\n{context}" in prompt

    def test_empty_context_omits_section(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "")
        assert CONVERSATION_HEADER not in prompt

    def test_whitespace_only_context_omits_section(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "  \n\t ")
        assert CONVERSATION_HEADER not in prompt

    def test_context_is_stripped(self):
        context = "\nUser: hello\n"
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], context)
        assert f"{CONVERSATION_HEADER}\n\nUser: hello" in prompt
        assert f"{CONVERSATION_HEADER}\n\n\nUser" not in prompt


# ---------------------------------------------------------------------------
# build_answer_prompt — overall structure
# ---------------------------------------------------------------------------


class TestAnswerPromptStructure:
    def test_sections_appear_in_documented_order(self):
        prompt = _builder().build_answer_prompt("Q?", [_chunk()], "User: earlier")
        assert (
            prompt.index(SYSTEM_INSTRUCTIONS)
            < prompt.index(CHUNKS_HEADER)
            < prompt.index(CONVERSATION_HEADER)
            < prompt.index(QUESTION_HEADER)
        )

    def test_question_is_last_section(self):
        prompt = _builder().build_answer_prompt(
            "What is the capital?", [_chunk()], "User: earlier"
        )
        assert prompt.rstrip().endswith("What is the capital?")

    def test_question_renders_verbatim(self):
        question = "Multi-line\nquestion with 'quotes'?"
        prompt = _builder().build_answer_prompt(question, [_chunk()], "")
        assert f"{QUESTION_HEADER}\n\n{question}" in prompt

    def test_prompt_is_deterministic(self):
        builder = _builder()
        args = ("Q?", [_chunk(), _chunk("c2", text="second")], "User: hi")
        assert builder.build_answer_prompt(*args) == builder.build_answer_prompt(*args)

    def test_builder_is_stateless_across_calls(self):
        builder = _builder()
        first = builder.build_answer_prompt("Q1", [_chunk()], "ctx")
        second = builder.build_answer_prompt("Q2", [], "")
        assert "Q1" in first and "Q2" in second
        assert CHUNKS_HEADER in first and CHUNKS_HEADER not in second


# ---------------------------------------------------------------------------
# build_compaction_prompt
# ---------------------------------------------------------------------------


class TestCompactionPrompt:
    def test_intro_and_outro(self):
        prompt = _builder().build_compaction_prompt([_turn("user", "hi")])
        assert prompt.startswith("Summarize the following conversation turns.")
        assert "Focus on facts, decisions, and" in prompt
        assert prompt.endswith(
            "Provide a concise summary of the key points discussed so far:"
        )

    def test_turns_numbered_from_one_with_capitalized_roles(self):
        prompt = _builder().build_compaction_prompt(
            [_turn("user", "hi"), _turn("assistant", "hello"), _turn("user", "bye")]
        )
        assert "Turn 1 (User): hi" in prompt
        assert "Turn 2 (Assistant): hello" in prompt
        assert "Turn 3 (User): bye" in prompt
        assert "Turn 0" not in prompt

    def test_turns_preserve_order_and_content(self):
        prompt = _builder().build_compaction_prompt(
            [_turn("user", "a"), _turn("assistant", "b")]
        )
        assert prompt.index("Turn 1 (User): a") < prompt.index("Turn 2 (Assistant): b")

    def test_multiline_turn_content_preserved(self):
        prompt = _builder().build_compaction_prompt(
            [_turn("user", "line one\nline two")]
        )
        assert "Turn 1 (User): line one\nline two" in prompt

    def test_no_existing_summary_section_by_default(self):
        prompt = _builder().build_compaction_prompt([_turn("user", "hi")])
        assert "even earlier turns" not in prompt

    def test_existing_summary_included(self):
        prompt = _builder().build_compaction_prompt(
            [_turn("user", "hi")], existing_summary="Previously: X"
        )
        assert "Previously: X" in prompt
        assert "even earlier turns" in prompt
        # The previous summary appears before the turns to summarize.
        assert prompt.index("Previously: X") < prompt.index("Turn 1")

    def test_whitespace_only_existing_summary_omitted(self):
        prompt = _builder().build_compaction_prompt(
            [_turn("user", "hi")], existing_summary="  \n"
        )
        assert "even earlier turns" not in prompt

    def test_single_turn(self):
        prompt = _builder().build_compaction_prompt([_turn("assistant", "only")])
        assert "Turn 1 (Assistant): only" in prompt
        assert "Turn 2" not in prompt

    def test_empty_turns_raises(self):
        with pytest.raises(ValueError, match="turns_to_compact"):
            _builder().build_compaction_prompt([])

    def test_prompt_is_deterministic(self):
        builder = _builder()
        turns = [_turn("user", "a"), _turn("assistant", "b")]
        args = (turns, "old summary")
        assert builder.build_compaction_prompt(
            *args
        ) == builder.build_compaction_prompt(*args)


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------


class TestPackageExports:
    def test_agent_package_reexports_prompt_builder(self):
        import rag_system.retrieve.agent as agent_pkg

        assert agent_pkg.PromptBuilder is PromptBuilder

    def test_retrieve_package_reexports_prompt_builder(self):
        import rag_system.retrieve as retrieve_pkg

        assert retrieve_pkg.PromptBuilder is PromptBuilder
