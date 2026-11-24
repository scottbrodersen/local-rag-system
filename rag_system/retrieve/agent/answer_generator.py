"""Answer-generation agent: search → prompt → LLM → response.

:class:`AnswerAgent` is the "brain" of the retrieval workflow.  For each
user question it:

1. runs hybrid search (:class:`HybridSearcher`) over the Qdrant chunk
   collection;
2. optionally re-ranks the candidates (an injected ``Reranker`` —
   the agent works fine without one);
3. renders the conversation context (:class:`Conversation`, which may
   trigger LLM-backed compaction);
4. builds the answer prompt (:class:`PromptBuilder`);
5. calls the chat model (an OpenAI-compatible chat endpoint) with the
   prompt as a single user message, streaming the completion
   (``stream=True``);
6. records the exchange in the conversation and returns an
   :class:`AnswerResponse` with the answer text, per-source citations,
   and an overall confidence.

**Streaming.**  :meth:`AnswerAgent.answer_stream` is the streaming
variant of :meth:`AnswerAgent.answer`: it yields the answer
's text chunks (``str``) as they arrive from the LLM and yields the
final :class:`AnswerResponse` as its last item.  Fallback responses
(no-info / LLM-unavailable) are yielded in place of chunks.  The
console prints each chunk as it arrives and takes the
citations from the final response.  :meth:`AnswerAgent.answer` is
implemented by consuming ``answer_stream`` and returning its final
response.  (Context compaction still uses a non-streaming completion,
since its output is consumed internally.)

**Fallbacks**:

- empty search results → the fixed "no information in the documents"
  message; no LLM call is made and no turn is recorded;
- LLM unavailable (any ``openai.OpenAIError``) or an empty completion →
  the fixed "currently unavailable" message, marked ``degraded=True``;
  no turn is recorded, so the user can simply retry.

Search-infrastructure failures (:class:`EmbeddingError`,
:class:`VectorStoreError`) are *not* swallowed here — they propagate so
the console can distinguish "the store is down" from a
legitimate "no matches" answer.

The chat client is an ``openai.OpenAI`` instance pointed at the
configured OpenAI-compatible server (local servers typically accept any
API key); tests inject a scripted stand-in via *llm_client*.  When no
:class:`Conversation` is supplied, one is created automatically: the
context window is taken from ``config.context.max_context_tokens`` and
the compaction summarizer is wired to the chat model using the
compaction prompt.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Protocol

import openai
from openai import OpenAI

from rag_system.config import RetrievalConfig
from rag_system.ingest.embedding.embedder import Embedder
from rag_system.ingest.storage.qdrant_store import QdrantStore
from rag_system.retrieve.agent.conversation import Conversation
from rag_system.retrieve.agent.prompt_builder import PromptBuilder
from rag_system.retrieve.search.hybrid_search import HybridSearcher
from rag_system.retrieve.search.models import SearchResult, SearchResults

logger = logging.getLogger(__name__)

#: Fallback answer when the search produced no results.
NO_INFO_MESSAGE = "I don't have information about that in the documents"

#: Fallback answer when the LLM is unavailable or returns no content.
LLM_UNAVAILABLE_MESSAGE = "I'm currently unavailable, please try again later"


@dataclass
class AnswerResponse:
    """Result of answering a question.

    Attributes:
        answer: The answer text, or a fallback message (see module
            docstring) when the question could not be answered.
        sources: One dict per distinct source, in ranked result order:
            ``{"file_path": ..., "page_number": ..., "confidence": ...}``.
            Empty for fallback responses.
        confidence: Overall confidence in the answer (0.0–1.0) — the
            mean of the per-source confidences, or 0.0 for fallback
            responses.  Every per-source confidence sits on the same
            relative 0–1 scale (re-ranker relevance, or the chunk's
            RRF score relative to the top result's — see
            :meth:`AnswerAgent._build_sources`), so the mean is
            meaningful and comparable within and across answers.
            It is a measure of relative match strength, not an
            absolute probability.
        search_results: The search results backing the answer (kept for
            debugging/logging).
        degraded: True when the LLM failed mid-stream (or returned no
            content) after some answer text may already have been
            streamed — the answer text is a fallback message, not a
            complete answer.  Consumers (the console) use this to
            surface the failure instead of silently presenting a
            truncated answer as final.  False for normal answers and
            for the no-info fallback.
    """

    answer: str
    sources: list[dict] = field(default_factory=list)
    confidence: float = 0.0
    search_results: SearchResults = field(default_factory=SearchResults)
    degraded: bool = False


class Reranker(Protocol):
    """Structural type for an optional result re-ranker."""

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """Return *results* re-ordered (and optionally filtered) by relevance."""
        ...


class AnswerAgent:
    """Main agent that orchestrates search + LLM for answering.

    Args:
        store: Qdrant store holding the chunk collection.
        config: Retrieval settings (``llm``, ``search``, ``context``).
        embedder: Embedding client used to embed the query text
            (passed through to :class:`HybridSearcher`).
        conversation: Session conversation.  When ``None``, one is
            created from ``config.context`` (including the context
            window, ``max_context_tokens``) with the compaction
            summarizer wired to the chat model.
        llm_client: OpenAI-compatible chat client.  When ``None``, one
            is created from ``config.llm.api_url`` (local servers
            typically accept any key).  Inject a stand-in in tests.
        reranker: Optional re-ranker applied between search and prompt
            building; ``None`` disables re-ranking.
    """

    def __init__(
        self,
        store: QdrantStore,
        config: RetrievalConfig,
        embedder: Embedder,
        conversation: Conversation | None = None,
        llm_client: OpenAI | None = None,
        reranker: Reranker | None = None,
    ) -> None:
        self._config = config
        self._searcher = HybridSearcher(store, config.search, embedder)
        self._reranker = reranker
        self._prompt_builder = PromptBuilder(config)
        self._llm_client = llm_client or OpenAI(
            api_key="not-needed", base_url=config.llm.api_url
        )
        if conversation is None:
            conversation = Conversation(
                config.context,
                config.context.max_context_tokens,
                summarizer=self._summarize_turns,
            )
        self._conversation = conversation

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @property
    def conversation(self) -> Conversation:
        """The session conversation (exposed for ``/clear`` and ``/status``)."""
        return self._conversation

    def answer(self, user_question: str) -> AnswerResponse:
        """Process a user question and return the answer with metadata.

        Consumes :meth:`answer_stream` and returns its final
        :class:`AnswerResponse` (the streamed text chunks are
        discarded).  See the module docstring for the orchestration
        steps and fallbacks.  Fallback responses (no results / LLM
        unavailable) are returned, not raised.

        Raises:
            EmbeddingError: If the query embedding step fails.
            VectorStoreError: If a Qdrant search leg fails.
        """
        response: AnswerResponse | None = None
        for item in self.answer_stream(user_question):
            if isinstance(item, AnswerResponse):
                response = item
        if response is None:  # pragma: no cover — defensive invariant
            raise AssertionError(
                "answer_stream did not yield a final AnswerResponse"
            )
        return response

    def answer_stream(
        self, user_question: str
    ) -> Iterator[str | AnswerResponse]:
        """Process a user question, yielding the answer as it is generated.

        Streaming contract (consumed by the console):

        - text chunks (``str``) are yielded as they arrive from the LLM;
        - the final item is always an :class:`AnswerResponse` — either
          the completed answer (with sources and confidence) or a
          fallback response (no-info / LLM-unavailable).

        Fallback responses are yielded in place of chunks, except when
        the stream fails mid-way: chunks already yielded remain, and
        the final response is the unavailable fallback.  No
        conversation turn is recorded for fallback responses.

        The unavailable fallback is marked ``degraded=True`` so a
        consumer can tell a mid-stream failure (partial text already
        printed) apart from a complete answer.

        Raises:
            EmbeddingError: If the query embedding step fails.
            VectorStoreError: If a Qdrant search leg fails.
        """
        # 1. Search (infrastructure errors propagate to the caller).
        search_results = self._searcher.search(user_question)

        # 2. No results → no-info fallback (no LLM call, no turn).
        if search_results.is_empty:
            logger.info(
                "No search results for %r — returning no-info response",
                user_question,
            )
            yield self._build_no_info_response(search_results)
            return

        # 3. Optional re-ranking.  A re-ranker may filter all
        #    candidates away; with nothing left to ground an answer in,
        #    fall back to the no-info response (no LLM call, no turn).
        if self._reranker is not None:
            items = self._reranker.rerank(user_question, search_results.items)
            search_results = SearchResults(items=items, query=search_results.query)
            if search_results.is_empty:
                logger.info(
                    "Re-ranker filtered all results for %r — returning no-info response",
                    user_question,
                )
                yield self._build_no_info_response(search_results)
                return

        # 4. Conversation context (may trigger compaction → LLM call).
        conversation_context = self._conversation.get_context()

        # 5. Build the prompt.
        prompt = self._prompt_builder.build_answer_prompt(
            user_question, search_results.items, conversation_context
        )

        # 6. Generate the answer, yielding each chunk as it arrives.
        parts: list[str] = []
        try:
            for chunk in self._chat_completion_stream(prompt):
                parts.append(chunk)
                yield chunk
        except openai.OpenAIError as exc:
            logger.error("LLM unavailable while answering %r: %s", user_question, exc)
            yield self._build_unavailable_response(search_results)
            return
        answer_text = "".join(parts)
        if not answer_text.strip():
            logger.warning("LLM returned an empty answer for %r", user_question)
            yield self._build_unavailable_response(search_results)
            return
        answer_text = answer_text.strip()

        # 7. Record the exchange in conversation memory.
        self._conversation.add_turn("user", user_question)
        self._conversation.add_turn("assistant", answer_text)

        sources = self._build_sources(search_results.items)
        confidence = self._overall_confidence(sources)
        logger.info(
            "Answered %r: %d source(s), confidence %.2f",
            user_question,
            len(sources),
            confidence,
        )
        yield AnswerResponse(
            answer=answer_text,
            sources=sources,
            confidence=confidence,
            search_results=search_results,
        )

    # ------------------------------------------------------------------
    # LLM
    # ------------------------------------------------------------------

    def _chat_completion(self, prompt: str) -> str:
        """Call the chat model with *prompt* as a single user message.

        Non-streaming variant, used for context compaction (whose output
        is consumed internally, not surfaced to the user).

        Returns the completion content (``""`` when the model produced
        none).

        Raises:
            openai.OpenAIError: On any API/connection failure, or when
                the response carries no choices.
        """
        llm = self._config.llm
        response = self._llm_client.chat.completions.create(
            model=llm.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=llm.temperature,
            max_tokens=llm.max_tokens,
        )
        if not response.choices:
            raise openai.OpenAIError("LLM response contained no choices")
        return response.choices[0].message.content or ""

    def _chat_completion_stream(self, prompt: str) -> Iterator[str]:
        """Call the chat model with *prompt* as a single user message,
        streaming the completion (``stream=True``).

        Yields each non-empty content delta as it arrives (``None``
        deltas and events without choices — e.g. the final
        finish-reason event — are skipped).

        Raises:
            openai.OpenAIError: On any API/connection failure, whether
                before the first chunk or mid-stream.
        """
        llm = self._config.llm
        response = self._llm_client.chat.completions.create(
            model=llm.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=llm.temperature,
            max_tokens=llm.max_tokens,
            stream=True,
        )
        for event in response:
            if not event.choices:
                continue
            delta = event.choices[0].delta
            if delta is not None and delta.content:
                yield delta.content

    def _summarize_turns(self, existing_summary: str, turns: list[dict[str, str]]) -> str:
        """Compaction callback for :class:`Conversation` (LLM-backed).

        Builds the compaction prompt and sends it to the chat model.
        Exceptions propagate; :class:`Conversation` catches them and
        degrades to keeping all turns verbatim.
        """
        prompt = self._prompt_builder.build_compaction_prompt(
            turns, existing_summary=existing_summary
        )
        return self._chat_completion(prompt)

    # ------------------------------------------------------------------
    # Response construction
    # ------------------------------------------------------------------

    @staticmethod
    def _build_no_info_response(search_results: SearchResults) -> AnswerResponse:
        """Fallback response for an empty result set."""
        return AnswerResponse(
            answer=NO_INFO_MESSAGE,
            sources=[],
            confidence=0.0,
            search_results=search_results,
        )

    @staticmethod
    def _build_unavailable_response(search_results: SearchResults) -> AnswerResponse:
        """Fallback response for an LLM failure (or empty completion).

        Marked ``degraded=True`` so a consumer that already streamed
        partial answer text can surface the failure instead of
        presenting the truncated answer as final.
        """
        return AnswerResponse(
            answer=LLM_UNAVAILABLE_MESSAGE,
            sources=[],
            confidence=0.0,
            search_results=search_results,
            degraded=True,
        )

    @staticmethod
    def _build_sources(items: list[SearchResult]) -> list[dict]:
        """Build the per-source dicts, deduplicated by (file, page).

        Sources keep the ranked result order.  Every source's
        confidence sits on the same relative 0–1 scale, so per-source
        and overall confidences are comparable within and across
        answers:

        - a chunk the re-ranker scored carries its LLM-assigned
          relevance (0.0–1.0); the re-ranker scores every surviving
          chunk, so a re-ranked answer never mixes scales;
        - otherwise the chunk's RRF score relative to the top
          result's RRF score (a rank ratio in (0, 1] — the top
          result is 1.0 by definition).

        The raw dense cosine similarity is deliberately *not* used:
        it is an absolute score on an embedding-model-dependent scale
        (Qdrant's Cosine similarity can even be negative), and mixing
        it with the RRF rank ratio would make the overall confidence
        depend on which search leg found each chunk.  Values are
        clamped to [0, 1] and rounded to 4 decimals.
        """
        top_rrf = max((item.rrf_score for item in items), default=0.0)
        sources: list[dict] = []
        seen: set[tuple[str, int]] = set()
        for item in items:
            key = (item.file_path, item.page_number)
            if key in seen:
                continue
            seen.add(key)
            if item.rerank_score is not None:
                confidence = item.rerank_score
            elif top_rrf > 0:
                confidence = item.rrf_score / top_rrf
            else:
                confidence = 0.0
            sources.append(
                {
                    "file_path": item.file_path,
                    "page_number": item.page_number,
                    "confidence": round(min(max(confidence, 0.0), 1.0), 4),
                }
            )
        return sources

    @staticmethod
    def _overall_confidence(sources: list[dict]) -> float:
        """Overall answer confidence: mean of the per-source confidences.

        All per-source confidences are on the same relative 0–1 scale
        (see :meth:`_build_sources`), so the mean is a meaningful
        measure of how strongly the sources match the query relative
        to the best candidate — not an absolute probability.
        """
        if not sources:
            return 0.0
        return round(sum(source["confidence"] for source in sources) / len(sources), 4)
