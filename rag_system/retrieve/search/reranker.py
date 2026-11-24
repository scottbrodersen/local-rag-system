"""Optional LLM-based re-ranking of hybrid-search candidates.

:class:`LLMReranker` is an *optional* refinement stage: after
:class:`HybridSearcher` has merged its dense and sparse legs with RRF,
the top candidates can be passed to the chat LLM for a final relevance
judgment.  This is useful when the RRF scores are ambiguous (e.g. the
top candidates are close together) and a language model can better
decide which chunks actually answer the query.

The re-ranker is deliberately decoupled from :class:`AnswerAgent`,
which accepts any object satisfying the ``Reranker`` protocol
(``rerank(query, results) -> list[SearchResult]``); the agent works
fine without one (plain RRF), and wiring an ``LLMReranker`` in is the
caller's choice (e.g. ``main.py``).

**How it works:** the re-ranker sends the query and every candidate
chunk to the LLM in a single prompt, asking for a JSON array of
``{"chunk_index": N, "relevance": R}`` objects (one per chunk, with
*relevance* in [0, 1]).  The response is parsed defensively (the LLM
may wrap the JSON in markdown fences or stray prose), the chunks are
re-ordered by LLM-assigned relevance (ties keep the LLM's own array
order), each surviving chunk carries its relevance in
``SearchResult.rerank_score``, and chunks scoring below
``SearchConfig.min_confidence`` are dropped.

**Fallback** (LLM error → fall back to RRF-only results): if the LLM
call fails (any
``openai.OpenAIError``) or the response cannot be parsed as a
relevance array, the original results are returned unchanged in RRF
order.  Re-ranking is a refinement, never a hard dependency of
answering.
"""

from __future__ import annotations

import json
import logging
import math
import re
from dataclasses import replace

import openai
from openai import OpenAI

from rag_system.config import SearchConfig
from rag_system.retrieve.search.models import SearchResult

logger = logging.getLogger(__name__)

#: Prompt template for the relevance-scoring LLM call.  ``{query}`` is
#: the user's question and ``{chunks}`` is one ``Chunk N:<text>`` block
#: per candidate (1-based display numbers).
RERANK_PROMPT_TEMPLATE = """\
You are a relevance scorer. Given a user query and several text chunks,
rank each chunk by how well it answers the query. Assign a relevance score
from 0.0 (completely irrelevant) to 1.0 (perfectly relevant).

User Query: {query}

{chunks}
Return your answer as a JSON array of objects, one per chunk:
[{{"chunk_index": 0, "relevance": 0.85}}, ...]

chunk_index is the 0-based index of the chunk (Chunk 1 is chunk_index 0).
Order the array from most to least relevant. Respond with the JSON array
only — no prose, no markdown."""


class LLMReranker:
    """Re-rank search candidates using LLM judgment.

    Args:
        client: OpenAI-compatible chat client (the local LLM server;
            tests may inject a stand-in).
        model: Model name/alias to request for the scoring call.
        config: Search settings — ``min_confidence`` is the relevance
            threshold below which chunks are dropped.
    """

    def __init__(self, client: OpenAI, model: str, config: SearchConfig) -> None:
        self._client = client
        self._model = model
        self._config = config

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        """Ask the LLM to rank *results* by relevance to *query*.

        Returns the results sorted by LLM-assigned relevance, each
        carrying its relevance in ``rerank_score``, with chunks below
        ``config.min_confidence`` dropped.  Returns ``[]`` when
        *results* is empty (no LLM call is made).

        On an LLM error or an unparseable response, the input results
        are returned unchanged (RRF order, ``rerank_score`` untouched)
        — the "fall back to RRF-only results" behavior.
        """
        if not results:
            return []

        try:
            content = self._score(query, results)
        except openai.OpenAIError as exc:
            logger.warning(
                "LLM re-ranking failed for %r (%s) — falling back to RRF order",
                query,
                exc,
            )
            return list(results)

        ordered_scores = self._parse_scores(content, len(results))
        if ordered_scores is None:
            logger.warning(
                "Could not parse LLM re-ranking response for %r (%r) — "
                "falling back to RRF order",
                query,
                content[:200],
            )
            return list(results)

        ranked = self._apply_scores(results, ordered_scores)
        kept = [
            item for item in ranked if item.rerank_score >= self._config.min_confidence
        ]
        logger.info(
            "Re-ranked %d result(s) for %r: kept %d (min_confidence=%.2f)",
            len(results),
            query,
            len(kept),
            self._config.min_confidence,
        )
        return kept

    # ------------------------------------------------------------------
    # LLM call
    # ------------------------------------------------------------------

    def _score(self, query: str, results: list[SearchResult]) -> str:
        """Call the LLM and return the raw completion content.

        Raises:
            openai.OpenAIError: On any API/connection failure, or when
                the response carries no choices.
        """
        prompt = self._build_prompt(query, results)
        response = self._client.chat.completions.create(
            model=self._model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
        )
        if not response.choices:
            raise openai.OpenAIError("LLM reranker response contained no choices")
        return response.choices[0].message.content or ""

    @staticmethod
    def _build_prompt(query: str, results: list[SearchResult]) -> str:
        """Render the relevance-scoring prompt for *query* and *results*."""
        chunks = "\n\n".join(
            f"Chunk {index}:\n{item.chunk_text}"
            for index, item in enumerate(results, start=1)
        )
        return RERANK_PROMPT_TEMPLATE.format(query=query, chunks=chunks)

    # ------------------------------------------------------------------
    # Response parsing
    # ------------------------------------------------------------------

    def _parse_scores(self, content: str, count: int) -> list[tuple[int, float]] | None:
        """Parse the LLM's relevance array into ``[(index, relevance), ...]``.

        The result preserves the LLM's own array order (its stated
        ranking).  The parse is defensive: markdown code fences and
        stray prose around the JSON array are tolerated.  Entries are
        validated (integer index within range, finite numeric
        relevance, first occurrence wins on duplicates) and relevance
        is clamped to [0, 1].

        Returns ``None`` when the content is empty or does not contain
        a parseable JSON array — the caller then falls back to the
        RRF-only results.
        """
        if not content or not content.strip():
            return None
        try:
            array = json.loads(self._extract_json_array(content))
        except ValueError as exc:
            logger.debug("Reranker response is not valid JSON: %s", exc)
            return None
        if not isinstance(array, list):
            logger.debug("Reranker JSON is not an array: %r", type(array).__name__)
            return None

        scores: dict[int, float] = {}
        ordered: list[tuple[int, float]] = []
        for entry in array:
            if not isinstance(entry, dict):
                continue
            index = _as_int(entry.get("chunk_index"))
            relevance = _as_relevance(entry.get("relevance"))
            if index is None or relevance is None:
                continue
            if not 0 <= index < count or index in scores:
                continue
            scores[index] = min(max(relevance, 0.0), 1.0)
            ordered.append((index, scores[index]))
        return ordered

    @staticmethod
    def _extract_json_array(text: str) -> str:
        """Extract the outermost JSON array from *text*.

        Tolerates a markdown code fence (e.g. a ``json``-tagged block)
        and prose before/after the array.

        Raises:
            ValueError: If no array brackets are present.
        """
        stripped = text.strip()
        if "```" in stripped:
            fenced = re.search(r"```(?:json)?\s*(.*?)```", stripped, re.DOTALL)
            if fenced:
                stripped = fenced.group(1).strip()
        start = stripped.find("[")
        end = stripped.rfind("]")
        if start == -1 or end < start:
            raise ValueError("no JSON array found in LLM response")
        return stripped[start : end + 1]

    # ------------------------------------------------------------------
    # Applying scores
    # ------------------------------------------------------------------

    @staticmethod
    def _apply_scores(
        results: list[SearchResult], ordered_scores: list[tuple[int, float]]
    ) -> list[SearchResult]:
        """Re-order *results* by LLM relevance, annotating each with it.

        Chunks the LLM scored come first in the LLM's own array order
        (a stable sort by descending relevance keeps that order among
        ties); chunks the LLM omitted are treated as irrelevant
        (relevance 0.0) and come last, in their original order.  Input
        objects are not mutated — each result is returned as a copy
        with ``rerank_score`` set.
        """
        ranked = [
            replace(results[index], rerank_score=relevance)
            for index, relevance in ordered_scores
        ]
        scored = {index for index, _ in ordered_scores}
        for index, item in enumerate(results):
            if index not in scored:
                ranked.append(replace(item, rerank_score=0.0))
        # Stable sort: equal relevance keeps the LLM's array order.
        ranked.sort(key=lambda item: -item.rerank_score)
        return ranked


def _as_int(value: object) -> int | None:
    """Coerce an LLM-supplied ``chunk_index`` to an ``int`` (or ``None``)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _as_relevance(value: object) -> float | None:
    """Coerce an LLM-supplied ``relevance`` to a finite ``float`` (or ``None``)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        value = float(value)
    elif isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return value if math.isfinite(value) else None
