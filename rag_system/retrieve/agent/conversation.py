"""Conversation memory with token-budget-aware context compaction.

A :class:`Conversation` stores the turn history of a single session and
renders it as the context string sent to the LLM.  While the estimated
size of that context (~4 characters per token) stays below
``compaction_threshold`` of the model's context window, every turn is
kept verbatim.  Once the budget is exceeded, the turns older than the
last ``compaction_keep_recent`` are summarized into a short "earlier
context" paragraph; only the recent turns remain in history.  If the
most recent turns *alone* still exceed the budget (e.g. a few very
large turns), compaction continues by folding the oldest of those
recent turns into the summary one at a time until the context fits
again or the history is reduced to the summary alone.  This keeps
compaction from stalling once the history has shrunk to
``compaction_keep_recent`` turns — ``compaction_keep_recent`` is a
preference, the token budget always wins.

The summarizer is injected as a plain callable with the signature
``(existing_summary, turns) -> summary`` so this module has no
LLM-client dependency: the agent wires it to the chat model
using the compaction prompt.  ``existing_summary`` carries the current
compacted summary (or ``""``) so repeated compactions can fold earlier
knowledge into the new one instead of losing it.  Every summarization
failure degrades to the safe fallback — all turns stay
verbatim and nothing is ever dropped:

- no summarizer configured → keep everything (warning);
- summarizer raises → keep everything (error);
- summarizer returns an empty summary → keep everything (warning);
- history is empty but the summary alone exceeds the budget → warn,
  there is nothing left to compact.

The model's context window is configured via
``ContextConfig.max_context_tokens``.
"""

from __future__ import annotations

import logging
from collections.abc import Callable

from rag_system.config import ContextConfig

logger = logging.getLogger(__name__)

#: Roles a conversation turn may have.
VALID_ROLES = ("user", "assistant")

#: Rough token estimate: ~4 characters per token (the same heuristic the
#: ingest embedder uses for rate limiting).
CHARS_PER_TOKEN = 4

#: Preamble rendered before the compacted summary in
#: :meth:`Conversation.get_context`.
COMPACTED_INTRO = (
    "Earlier in this conversation, the following topics were discussed:"
)

#: Compaction summarizer: ``(existing_summary, turns) -> summary``.
#: ``turns`` are the older turns to summarize; the returned string
#: replaces the current compacted summary and must fold its key points
#: in when ``existing_summary`` is non-empty.
Summarizer = Callable[[str, list[dict[str, str]]], str]


def estimate_tokens(text: str) -> int:
    """Rough token count for *text*: ``len(text) / 4``, floor-divided.

    A deliberate, tokenizer-free approximation — accurate enough for
    threshold checks, not for billing.
    """
    return len(text) // CHARS_PER_TOKEN


class Conversation:
    """Manages conversation history with context compaction.

    Args:
        config: Context settings (turn cap, compaction threshold, and
            the preferred number of recent turns kept verbatim after
            compaction).
        max_context_tokens: The LLM's context window in tokens, e.g.
            from ``ContextConfig.max_context_tokens``. Compaction
            triggers when the
            estimated conversation-context size exceeds
            ``compaction_threshold * max_context_tokens``.
        summarizer: Optional compaction callback
            (``existing_summary, turns) -> summary``), typically an LLM
            call wired up by the agent. It receives the current
            summary (empty string initially) and the turns to fold
            into it. When ``None`` — or when it raises or returns an
            empty summary — compaction degrades to keeping all turns
            verbatim, so no information is ever lost.

    Raises:
        ValueError: If *max_context_tokens* is less than 1.
    """

    def __init__(
        self,
        config: ContextConfig,
        max_context_tokens: int,
        summarizer: Summarizer | None = None,
    ) -> None:
        if max_context_tokens < 1:
            raise ValueError(
                f"max_context_tokens must be >= 1, got {max_context_tokens}"
            )
        self._config = config
        self._max_tokens = max_context_tokens
        self._summarizer = summarizer
        self._history: list[dict[str, str]] = []
        self._compacted: str = ""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_turn(self, role: str, content: str) -> None:
        """Add a conversation turn (user message or assistant response).

        Args:
            role: ``"user"`` or ``"assistant"``.
            content: The turn text.

        Raises:
            ValueError: If *role* is not a valid role.

        The turn is appended to the in-memory history, which is then
        trimmed to ``max_history_turns`` (oldest first). Token-based
        compaction is deferred to :meth:`get_context` so it runs right
        before the context is read for an LLM call.
        """
        if role not in VALID_ROLES:
            raise ValueError(
                f"Invalid role {role!r}; expected one of "
                f"{', '.join(VALID_ROLES)}"
            )
        self._history.append({"role": role, "content": content})
        self._enforce_turn_cap()

    def get_context(self) -> str:
        """Return the conversation context string to send to the LLM.

        Triggers compaction first (when the token budget is exceeded),
        then renders the compacted summary (if any) followed by the
        recent turns verbatim. Returns ``""`` for an empty
        conversation.
        """
        self._maybe_compact()
        return self._render_context()

    def get_turn_count(self) -> int:
        """Return the number of turns held in memory.

        Turns absorbed by compaction (replaced by the summary) are not
        counted.
        """
        return len(self._history)

    def clear(self) -> None:
        """Clear all history and the compacted summary."""
        self._history = []
        self._compacted = ""

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _enforce_turn_cap(self) -> None:
        """Drop the oldest turns once the history exceeds ``max_history_turns``."""
        cap = self._config.max_history_turns
        excess = len(self._history) - cap
        if excess <= 0:
            return
        del self._history[:excess]
        logger.warning(
            "History exceeded the %d-turn cap; dropped %d oldest turn(s) "
            "without summarizing",
            cap,
            excess,
        )

    def _maybe_compact(self) -> None:
        """Compact the context when it exceeds the budget.

        No-op while the estimated context size is at or below
        ``compaction_threshold * max_context_tokens``. Otherwise:

        1. the turns older than the last ``compaction_keep_recent``
           are folded into the running summary (if any exist);
        2. if the context still exceeds the budget — i.e. the most
           recent turns alone are too large — the oldest of the
           remaining turns are folded into the summary one at a time
           until the context fits again or the history is empty (only
           the summary remains).

        Folding recent turns is what keeps compaction from stalling
        once the history holds only ``compaction_keep_recent`` turns:
        as long as the budget is exceeded and the history is
        non-empty, there is always a turn that can be summarized.
        Folding one turn per summarizer call keeps as much recent
        detail verbatim as the budget allows. Any summarizer failure
        stops the process and keeps the remaining turns verbatim
        (nothing is ever lost).
        """
        threshold = self._config.compaction_threshold * self._max_tokens
        estimated = estimate_tokens(self._render_context())
        if estimated <= threshold:
            logger.debug(
                "Context ~%d tokens (limit %d) — no compaction needed",
                estimated,
                int(threshold),
            )
            return

        if self._summarizer is None:
            logger.warning(
                "Context ~%d tokens (limit %d) but no summarizer is "
                "configured; keeping all %d turns verbatim",
                estimated,
                int(threshold),
                len(self._history),
            )
            return

        if not self._history:
            logger.warning(
                "Context ~%d tokens (limit %d) but the history is empty; "
                "the compacted summary alone exceeds the budget and "
                "there is nothing left to compact",
                estimated,
                int(threshold),
            )
            return

        keep = self._config.compaction_keep_recent

        # Pass 1: fold the turns older than the recent window (if any).
        if len(self._history) > keep:
            older = self._history[:-keep]
            if not self._fold_into_summary(self._summarizer, older):
                return
            self._history = self._history[len(older):]
            if estimate_tokens(self._render_context()) <= threshold:
                logger.info(
                    "Compacted %d older turn(s) into a summary; %d recent "
                    "turn(s) kept verbatim (context ~%d tokens, limit %d)",
                    len(older),
                    len(self._history),
                    estimate_tokens(self._render_context()),
                    int(threshold),
                )
                return
            logger.warning(
                "Context still ~%d tokens (limit %d) after folding %d "
                "older turn(s); the recent turn(s) alone exceed the "
                "budget — folding them in as well",
                estimate_tokens(self._render_context()),
                int(threshold),
                len(older),
            )

        # Pass 2: the recent turns alone exceed the budget. Fold the
        # oldest of them into the summary one at a time until the
        # context fits again or the history is empty.
        folded = 0
        while self._history:
            if not self._fold_into_summary(self._summarizer, self._history[:1]):
                return
            self._history = self._history[1:]
            folded += 1
            if estimate_tokens(self._render_context()) <= threshold:
                logger.info(
                    "Folded %d recent turn(s) into the summary to fit the "
                    "budget; %d turn(s) kept verbatim (context ~%d tokens, "
                    "limit %d)",
                    folded,
                    len(self._history),
                    estimate_tokens(self._render_context()),
                    int(threshold),
                )
                return
        logger.warning(
            "Context ~%d tokens (limit %d) still exceeds the budget with "
            "only the summary left; nothing more to compact",
            estimate_tokens(self._render_context()),
            int(threshold),
        )

    def _fold_into_summary(
        self, summarizer: Summarizer, turns: list[dict[str, str]]
    ) -> bool:
        """Fold *turns* into the running compacted summary.

        Calls *summarizer* with the current summary and *turns* and
        replaces the summary with the (stripped) result. On any
        summarizer failure — exception or empty result — the summary
        is left untouched and ``False`` is returned so the caller can
        keep the turns verbatim (nothing is ever lost).
        """
        try:
            summary = summarizer(self._compacted, turns)
        except Exception as exc:  # noqa: BLE001 — safe fallback on any LLM error
            logger.error(
                "Compaction summarizer failed (%s); keeping all %d turns "
                "verbatim",
                exc,
                len(self._history),
            )
            return False
        if not summary or not summary.strip():
            logger.warning(
                "Compaction summarizer returned an empty summary; keeping "
                "all %d turns verbatim",
                len(self._history),
            )
            return False
        self._compacted = summary.strip()
        return True

    def _render_context(self) -> str:
        """Render the current context: compacted summary + verbatim turns."""
        parts: list[str] = []
        if self._compacted:
            parts.append(f"{COMPACTED_INTRO}\n{self._compacted}")
        parts.extend(
            f"{turn['role'].capitalize()}: {turn['content']}" for turn in self._history
        )
        return "\n\n".join(parts)
