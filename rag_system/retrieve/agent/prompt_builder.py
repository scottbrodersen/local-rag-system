"""Prompt construction for the answer-generation LLM.

:class:`PromptBuilder` renders the two prompts the agent needs:

- **Answer prompt** (:meth:`PromptBuilder.build_answer_prompt`) — a
  single flat string combining fixed system instructions, the
  retrieved chunks (each followed by its ``[Source: file, page N]``
  citation), the conversation context, and the user's question, in
  that order.  It is deliberately a plain string rather than a
  chat-message list: the LLM call in ``answer_generator.py`` wraps it
  as a single user message, which keeps the
  "retrieved chunks are the ONLY source of information" instruction
  adjacent to the evidence it governs.

- **Compaction prompt** (:meth:`PromptBuilder.build_compaction_prompt`)
  — the summarization prompt for :class:`Conversation`'s compaction
  path.  ``Conversation``'s summarizer callback receives
  ``(existing_summary, turns)``; the agent wires that to
  ``build_compaction_prompt(turns, existing_summary=...)`` followed
  by a chat-model call.

Both methods are pure string functions with no I/O, so they are
trivially unit-testable.
"""

from __future__ import annotations

import logging

from rag_system.config import RetrievalConfig
from rag_system.retrieve.search.models import SearchResult

logger = logging.getLogger(__name__)

#: Fixed system instructions prepended to every answer prompt.
SYSTEM_INSTRUCTIONS = """\
You are a factual answer assistant. Your ONLY source of information is the
retrieved document chunks below. Do NOT use any external knowledge.
Do NOT make up information.

If the retrieved chunks do not contain enough information to answer the
question, say exactly:
"I don't have enough information in the documents to answer that question."

Rules:
- Be concise. Answer the question directly.
- Cite your sources using the format: [Source: filename, page X]
- If multiple chunks support your answer, cite all relevant sources.
- If the question has parts, answer each part.
- Do not add disclaimers like "Based on the documents..." — just answer."""

#: Section header for the retrieved-chunks block.
CHUNKS_HEADER = "--- Retrieved Chunks ---"

#: Section header for the conversation-context block.
CONVERSATION_HEADER = "--- Previous Conversation ---"

#: Section header for the question block.
QUESTION_HEADER = "--- Question ---"

#: Compaction prompt template.  ``{existing_summary_section}`` is either
#: empty or a block carrying the previous compaction summary so repeated
#: compactions fold earlier knowledge into the new summary;
#: ``{turns}`` is one ``Turn N (Role): content`` line per turn.
COMPACTION_PROMPT_TEMPLATE = """\
Summarize the following conversation turns. Focus on facts, decisions, and
key information that may be needed for future context. Do not include
verbatim responses unless they contain critical details.
{existing_summary_section}
{turns}

Provide a concise summary of the key points discussed so far:"""


class PromptBuilder:
    """Builds structured prompts for the answer-generation LLM.

    Args:
        config: Retrieval settings for the session.  The current
            templates are static, but the config is kept so prompt
            tuning (e.g. citation style, answer length) can be made
            config-driven without changing the call sites.
    """

    def __init__(self, config: RetrievalConfig) -> None:
        self._config = config

    # ------------------------------------------------------------------
    # Citation formatting
    # ------------------------------------------------------------------

    @staticmethod
    def format_source_citation(file_path: str, page_number: int) -> str:
        """Format a chunk's source citation.

        Args:
            file_path: Source file the chunk came from.
            page_number: 1-based page number within the source file.

        Returns:
            The citation in the format the system instructions require,
            e.g. ``[Source: report.pdf, page 5]``.
        """
        return f"[Source: {file_path}, page {page_number}]"

    # ------------------------------------------------------------------
    # Answer prompt
    # ------------------------------------------------------------------

    def build_answer_prompt(
        self,
        user_question: str,
        retrieved_chunks: list[SearchResult],
        conversation_context: str,
    ) -> str:
        """Build the full prompt for the answer generator.

        The prompt is the system instructions followed by up to three
        labeled sections, in this order:

        1. ``--- Retrieved Chunks ---`` — each chunk's text followed by
           its source citation.  Omitted entirely when
           *retrieved_chunks* is empty (the agent handles the no-results
           case before building a prompt).
        2. ``--- Previous Conversation ---`` — the conversation context
           string from :class:`Conversation`.  Omitted when empty or
           whitespace-only.
        3. ``--- Question ---`` — always present.

        Args:
            user_question: The user's current question.
            retrieved_chunks: Ranked chunks from hybrid search, in
                presentation order.
            conversation_context: Prior-turn context (may be ``""``).

        Returns:
            The prompt as a single string.
        """
        sections: list[str] = [SYSTEM_INSTRUCTIONS]

        if retrieved_chunks:
            sections.append(
                CHUNKS_HEADER
                + "\n\n"
                + "\n\n".join(
                    self._format_chunk_block(chunk) for chunk in retrieved_chunks
                )
            )
        else:
            logger.debug("Building answer prompt with no retrieved chunks")

        if conversation_context and conversation_context.strip():
            sections.append(CONVERSATION_HEADER + "\n\n" + conversation_context.strip())

        sections.append(QUESTION_HEADER + "\n\n" + user_question)

        prompt = "\n\n".join(sections)
        logger.debug(
            "Built answer prompt (~%d chars, %d chunk(s), %d context chars)",
            len(prompt),
            len(retrieved_chunks),
            len(conversation_context),
        )
        return prompt

    @classmethod
    def _format_chunk_block(cls, chunk: SearchResult) -> str:
        """Render one chunk as ``<text>\n<citation>``."""
        return f"{chunk.chunk_text}\n{cls.format_source_citation(chunk.file_path, chunk.page_number)}"

    # ------------------------------------------------------------------
    # Compaction prompt
    # ------------------------------------------------------------------

    def build_compaction_prompt(
        self,
        turns_to_compact: list[dict],
        existing_summary: str = "",
    ) -> str:
        """Build the prompt for context compaction (summarization).

        Args:
            turns_to_compact: Turns to summarize, each a dict with
                ``role`` and ``content`` keys (the shape
                :class:`Conversation` history uses), in chronological
                order.
            existing_summary: Summary produced by a previous
                compaction, or ``""``.  When non-empty, it is included
                in the prompt so the new summary folds earlier
                knowledge in instead of losing it (see
                ``Conversation``'s ``Summarizer`` protocol).

        Returns:
            The compaction prompt as a single string.

        Raises:
            ValueError: If *turns_to_compact* is empty.
        """
        if not turns_to_compact:
            raise ValueError("turns_to_compact must not be empty")

        if existing_summary and existing_summary.strip():
            existing_summary_section = (
                "\nA summary of even earlier turns (fold its key points "
                "into the new summary):\n" + existing_summary.strip()
            )
        else:
            existing_summary_section = ""

        turns = "\n".join(
            f"Turn {index} ({turn['role'].capitalize()}): {turn['content']}"
            for index, turn in enumerate(turns_to_compact, start=1)
        )

        prompt = COMPACTION_PROMPT_TEMPLATE.format(
            existing_summary_section=existing_summary_section,
            turns=turns,
        )
        logger.debug(
            "Built compaction prompt for %d turn(s) (~%d chars)",
            len(turns_to_compact),
            len(prompt),
        )
        return prompt
