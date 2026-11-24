"""Tests for :class:`Conversation` and :func:`estimate_tokens`.

All tests are pure unit tests: the LLM is replaced by a scripted
summarizer fake (no network, no model), and the one YAML-wiring test
chdirs to the repo root so ``Config()`` finds ``config.yaml``.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pytest

from rag_system.config import Config, ContextConfig
from rag_system.retrieve.agent.conversation import Conversation, estimate_tokens

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class ScriptedSummarizer:
    """Scripted stand-in for the LLM compaction call.

    Records every call as ``(existing_summary, turns)``. Returns queued
    summaries in order (falling back to a default), echoes the existing
    summary, raises *error* on every call to simulate a dead LLM, or
    raises after *fail_after* successful calls to simulate a flaky one.
    """

    def __init__(
        self,
        summaries: list[str] | None = None,
        error: Exception | None = None,
        echo_existing: bool = False,
        fail_after: int | None = None,
    ) -> None:
        self.summaries = list(summaries or [])
        self.error = error
        self.echo_existing = echo_existing
        self.fail_after = fail_after
        self.calls: list[tuple[str, list[dict[str, str]]]] = []

    def __call__(self, existing_summary: str, turns: list[dict[str, str]]) -> str:
        self.calls.append((existing_summary, [dict(t) for t in turns]))
        if self.error is not None:
            raise self.error
        if self.fail_after is not None and len(self.calls) > self.fail_after:
            raise RuntimeError(f"scripted failure after {self.fail_after} call(s)")
        if self.echo_existing:
            # Echoes the existing summary so tests can observe (and prove)
            # what Conversation passed in — e.g. "SUM[]" vs "SUM[SUM[]]".
            return f"SUM[{existing_summary}]"
        if not self.summaries:
            return "default-summary"
        return self.summaries.pop(0)


def _context_config(**overrides) -> ContextConfig:
    # 200-token window * 0.5 threshold → compaction at 100 tokens
    # (~400 chars at 4 chars/token). Turn fixtures are sized relative
    # to that budget: "small" (~100-char turns) stay under it, the
    # default "medium" (150-char turns) exceed it in groups of five
    # while the two kept turns fit, and "big" (500-char turns) exceed
    # it one by one.
    kwargs = {"max_history_turns": 100, "compaction_threshold": 0.5, "compaction_keep_recent": 2}
    kwargs.update(overrides)
    return ContextConfig(**kwargs)


def _conversation(
    config: ContextConfig | None = None,
    max_tokens: int = 200,
    summarizer: ScriptedSummarizer | None = None,
) -> Conversation:
    return Conversation(config or _context_config(), max_tokens, summarizer)


def _fill(conv: Conversation, n: int, size: int = 150, start: int = 0) -> None:
    """Add *n* alternating user/assistant turns of exactly *size* chars."""
    for i in range(start, start + n):
        prefix = f"turn{i}-"
        role = "user" if i % 2 == 0 else "assistant"
        conv.add_turn(role, prefix + "x" * (size - len(prefix)))


def _logged(caplog, level: int, needle: str) -> bool:
    return any(
        record.levelno == level and needle in record.getMessage() for record in caplog.records
    )


# ---------------------------------------------------------------------------
# estimate_tokens
# ---------------------------------------------------------------------------


class TestEstimateTokens:
    def test_empty_text_is_zero(self):
        assert estimate_tokens("") == 0

    def test_four_chars_per_token(self):
        assert estimate_tokens("x" * 80) == 20

    def test_floors_remainder(self):
        assert estimate_tokens("x" * 79) == 19
        assert estimate_tokens("abc") == 0

    def test_counts_unicode_code_points(self):
        # 100 code points (CJK) → 25 tokens, same rule as the embedder
        assert estimate_tokens("中" * 100) == 25


# ---------------------------------------------------------------------------
# Conversation — construction & validation
# ---------------------------------------------------------------------------


class TestConversationConstruction:
    def test_invalid_max_context_tokens(self):
        with pytest.raises(ValueError):
            _conversation(max_tokens=0)
        with pytest.raises(ValueError):
            _conversation(max_tokens=-5)

    def test_new_conversation_is_empty(self):
        conv = _conversation()
        assert conv.get_turn_count() == 0
        assert conv.get_context() == ""


class TestContextConfigValidation:
    def test_defaults(self):
        config = ContextConfig()
        assert config.max_context_tokens == 4096
        assert config.max_history_turns == 20
        assert config.compaction_threshold == 0.8
        assert config.compaction_keep_recent == 5

    def test_max_context_tokens_accepts_configured_value(self):
        assert ContextConfig(max_context_tokens=65536).max_context_tokens == 65536

    def test_max_context_tokens_must_be_positive(self):
        with pytest.raises(ValueError):
            ContextConfig(max_context_tokens=0)

    @pytest.mark.parametrize("field", ["max_history_turns", "compaction_keep_recent"])
    def test_turn_counts_must_be_positive(self, field):
        with pytest.raises(ValueError):
            _context_config(**{field: 0})

    @pytest.mark.parametrize("threshold", [0.0, -0.2, 1.5])
    def test_threshold_must_be_in_open_unit_interval(self, threshold):
        with pytest.raises(ValueError):
            _context_config(compaction_threshold=threshold)

    def test_keep_recent_must_fit_within_cap(self):
        with pytest.raises(ValueError):
            _context_config(max_history_turns=2, compaction_keep_recent=5)


# ---------------------------------------------------------------------------
# Conversation — turn management
# ---------------------------------------------------------------------------


class TestTurnManagement:
    def test_add_turn_and_count(self):
        conv = _conversation()
        conv.add_turn("user", "hello")
        conv.add_turn("assistant", "hi there")
        assert conv.get_turn_count() == 2

    def test_invalid_role_rejected(self):
        conv = _conversation()
        with pytest.raises(ValueError, match="Invalid role"):
            conv.add_turn("system", "nope")
        assert conv.get_turn_count() == 0

    def test_context_renders_role_prefixed_turns(self):
        conv = _conversation()
        conv.add_turn("user", "hello")
        conv.add_turn("assistant", "hi there")
        assert conv.get_context() == "User: hello\n\nAssistant: hi there"

    def test_clear_resets_history_and_summary(self):
        summarizer = ScriptedSummarizer(echo_existing=True)
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 5)
        context = conv.get_context()  # compacts → summary "SUM[]"
        assert "SUM[]" in context
        assert conv.get_turn_count() == 2

        conv.clear()
        assert conv.get_turn_count() == 0
        assert conv.get_context() == ""

        # A fresh compaction after clear must start from an empty
        # existing summary; a leaked pre-clear summary would nest.
        _fill(conv, 5)
        context = conv.get_context()
        assert "SUM[]" in context
        assert "SUM[SUM[]" not in context

    def test_history_survives_context_reads(self):
        conv = _conversation()
        conv.add_turn("user", "hello")
        assert conv.get_context() == "User: hello"
        assert conv.get_context() == "User: hello"
        assert conv.get_turn_count() == 1


# ---------------------------------------------------------------------------
# Conversation — turn cap (max_history_turns)
# ---------------------------------------------------------------------------


class TestTurnCap:
    def test_oldest_turns_dropped_beyond_cap(self, caplog):
        caplog.set_level(logging.DEBUG)
        # Huge window → no token compaction, only the turn cap applies.
        config = _context_config(max_history_turns=3, compaction_threshold=1.0)
        conv = _conversation(config, max_tokens=10**9)
        for i in range(5):
            prefix = f"turn{i}"
            role = "user" if i % 2 == 0 else "assistant"
            conv.add_turn(role, prefix)
        assert conv.get_turn_count() == 3
        assert (
            conv.get_context() == "User: turn2\n\nAssistant: turn3\n\nUser: turn4"
        )
        assert _logged(caplog, logging.WARNING, "dropped 1 oldest")

    def test_under_cap_nothing_dropped(self, caplog):
        caplog.set_level(logging.DEBUG)
        config = _context_config(max_history_turns=3, compaction_threshold=1.0)
        conv = _conversation(config, max_tokens=10**9)
        for i in range(3):
            conv.add_turn("user" if i % 2 == 0 else "assistant", f"turn{i}")
        assert conv.get_turn_count() == 3
        assert "turn0" in conv.get_context()
        assert not _logged(caplog, logging.WARNING, "dropped")


# ---------------------------------------------------------------------------
# Conversation — context compaction
# ---------------------------------------------------------------------------


class TestCompaction:
    def test_no_compaction_under_threshold(self):
        summarizer = ScriptedSummarizer()
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 2, size=100)  # ~54 tokens < 100 limit
        context = conv.get_context()
        assert summarizer.calls == []
        assert "turn0-" in context and "turn1-" in context
        assert "Earlier in this conversation" not in context
        assert conv.get_turn_count() == 2

    def test_compaction_summarizes_older_turns(self):
        summarizer = ScriptedSummarizer(["S1"])
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 5)  # ~640 tokens > 100 limit
        context = conv.get_context()

        assert len(summarizer.calls) == 1
        existing, older = summarizer.calls[0]
        assert existing == ""
        assert [t["content"][:6] for t in older] == ["turn0-", "turn1-", "turn2-"]

        assert context.startswith("Earlier in this conversation,")
        assert "S1" in context
        assert "turn3-" in context and "turn4-" in context  # recent kept verbatim
        assert "turn0-" not in context and "turn2-" not in context
        assert conv.get_turn_count() == 2

    def test_compaction_is_stable_after_history_shrinks(self):
        summarizer = ScriptedSummarizer(["S1"])
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 5)
        conv.get_context()  # compacts 3 → 1 summarizer call
        conv.get_context()  # 2 turns <= keep-recent 2 → nothing to compact
        assert len(summarizer.calls) == 1

    def test_repeated_compaction_folds_previous_summary(self):
        summarizer = ScriptedSummarizer(echo_existing=True)
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 5)
        conv.get_context()  # first compaction → "SUM[]"
        assert len(summarizer.calls) == 1
        assert summarizer.calls[0][0] == ""

        _fill(conv, 5, start=5)  # grow history again
        conv.get_context()  # second compaction
        assert len(summarizer.calls) == 2
        assert summarizer.calls[1][0] == "SUM[]"  # previous summary passed in
        assert [t["content"][:6] for t in summarizer.calls[1][1]] == [
            "turn3-",
            "turn4-",
            "turn5-",
            "turn6-",
            "turn7-",
        ]
        context = conv.get_context()  # stable — no third call
        assert "SUM[SUM[]]" in context  # nested summary = folded in
        assert "turn8-" in context and "turn9-" in context
        assert conv.get_turn_count() == 2

    def test_recent_turns_folded_in_when_they_alone_exceed_budget(self, caplog):
        """The old stall: history holds only keep-recent turns that alone
        exceed the budget. Compaction must now fold the oldest of them
        into the summary (one per call) until the context fits again.
        """
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer()
        config = _context_config(compaction_keep_recent=5)
        conv = _conversation(config, summarizer=summarizer)
        _fill(conv, 5, size=250)  # ~324 tokens > 100, nothing older than keep-recent
        context = conv.get_context()

        # Four folds: t0, t1, t2, t3 — one turn per call, oldest first.
        assert [[t["content"][:6] for t in turns] for _, turns in summarizer.calls] == [
            ["turn0-"],
            ["turn1-"],
            ["turn2-"],
            ["turn3-"],
        ]
        # Each fold receives the summary the previous fold produced.
        assert [existing for existing, _ in summarizer.calls] == [
            "",
            "default-summary",
            "default-summary",
            "default-summary",
        ]
        assert "turn4-" in context  # newest turn kept verbatim
        for i in range(4):
            assert f"turn{i}-" not in context
        assert conv.get_turn_count() == 1
        assert estimate_tokens(context) <= 100  # back under budget
        assert "Earlier in this conversation" in context

    def test_over_budget_recent_turns_compact_and_stay_compact(self, caplog):
        """Direct regression for the stall: keep-recent 2 with two huge
        turns. The old code logged "keeping everything verbatim" and
        never compacted again; the new code folds both turns into the
        summary on the first read and is stable on the next.
        """
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer(echo_existing=True)
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 2, size=500)  # ~254 tokens > 100, nothing older than keep-recent
        context = conv.get_context()

        assert len(summarizer.calls) == 2
        assert [[t["content"][:6] for t in turns] for _, turns in summarizer.calls] == [
            ["turn0-"],
            ["turn1-"],
        ]
        assert summarizer.calls[0][0] == ""
        assert summarizer.calls[1][0] == "SUM[]"
        assert conv.get_turn_count() == 0  # only the summary remains
        assert "turn0-" not in context and "turn1-" not in context
        assert "SUM[SUM[]]" in context
        assert estimate_tokens(context) <= 100

        context = conv.get_context()  # stable: under budget, nothing to fold
        assert len(summarizer.calls) == 2
        assert conv.get_turn_count() == 0
        assert estimate_tokens(context) <= 100

    def test_only_as_many_recent_turns_folded_as_needed(self):
        """Pass 2 stops the moment the context fits again, keeping as
        much recent detail verbatim as the budget allows.
        """
        summarizer = ScriptedSummarizer()
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 2, size=250)  # ~129 tokens > 100; two turns kept
        context = conv.get_context()

        # Folding just the oldest turn brings the context under budget.
        assert len(summarizer.calls) == 1
        assert [[t["content"][:6] for t in turns] for _, turns in summarizer.calls] == [
            ["turn0-"],
        ]
        assert "turn1-" in context  # newest turn survives verbatim
        assert "turn0-" not in context
        assert conv.get_turn_count() == 1
        assert estimate_tokens(context) <= 100

    def test_pass1_then_pass2_chain(self, caplog):
        """Five huge turns, keep-recent 2: pass 1 folds the three older
        turns, the two kept turns still exceed the budget, so pass 2
        folds them in one at a time until only the summary remains.
        """
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer(echo_existing=True)
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 5, size=500)
        context = conv.get_context()

        assert len(summarizer.calls) == 3
        # Call 1: the three turns older than the recent window.
        assert [t["content"][:6] for t in summarizer.calls[0][1]] == [
            "turn0-",
            "turn1-",
            "turn2-",
        ]
        # Calls 2–3: the kept turns, oldest first, summary folded in.
        assert [[t["content"][:6] for t in turns] for _, turns in summarizer.calls[1:]] == [
            ["turn3-"],
            ["turn4-"],
        ]
        assert summarizer.calls[1][0] == "SUM[]"
        assert summarizer.calls[2][0] == "SUM[SUM[]]"

        assert conv.get_turn_count() == 0
        assert "SUM[SUM[SUM[]]]" in context
        assert estimate_tokens(context) <= 100
        assert _logged(caplog, logging.WARNING, "folding them in as well")

    def test_summarizer_error_during_recent_fold_keeps_remaining_turns(self, caplog):
        """Pass 1 succeeds, then the summarizer dies mid pass 2: the
        already-folded turns stay folded, the remaining turns are kept
        verbatim — nothing is lost.
        """
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer(["S1"], fail_after=1)
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 4, size=500)  # keep-recent 2 → pass 1 folds t0,t1
        context = conv.get_context()

        assert len(summarizer.calls) == 2  # pass-1 call ok, pass-2 call raises
        assert [t["content"][:6] for t in summarizer.calls[0][1]] == ["turn0-", "turn1-"]
        assert [t["content"][:6] for t in summarizer.calls[1][1]] == ["turn2-"]
        assert conv.get_turn_count() == 2  # t2, t3 kept verbatim
        assert "S1" in context
        assert "turn2-" in context and "turn3-" in context
        assert "turn0-" not in context and "turn1-" not in context
        assert _logged(caplog, logging.ERROR, "keeping all 2 turns verbatim")

    def test_oversized_summary_exhausts_history_and_warns(self, caplog):
        """Even folding every turn into the summary can't fit the
        budget when the summary itself is huge: the history is
        exhausted, the context stays over budget, and a warning is
        logged — but the loop always terminates.
        """
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer(["y" * 500, "y" * 500])
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 2, size=500)
        context = conv.get_context()

        assert len(summarizer.calls) == 2
        assert conv.get_turn_count() == 0
        assert "turn0-" not in context and "turn1-" not in context
        assert estimate_tokens(context) > 100  # summary alone still too big
        assert _logged(caplog, logging.WARNING, "only the summary left")

    def test_successful_compaction_logged_info(self, caplog):
        caplog.set_level(logging.DEBUG)
        conv = _conversation(summarizer=ScriptedSummarizer(["S1"]))
        _fill(conv, 5)
        conv.get_context()
        assert _logged(caplog, logging.INFO, "Compacted 3 older turn(s)")


# ---------------------------------------------------------------------------
# Conversation — safe fallbacks (nothing is ever dropped)
# ---------------------------------------------------------------------------


class TestCompactionFallbacks:
    def test_summarizer_error_keeps_all_turns(self, caplog):
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer(error=RuntimeError("llm down"))
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 6)
        context = conv.get_context()
        assert len(summarizer.calls) == 1
        assert conv.get_turn_count() == 6
        assert "turn0-" in context and "turn5-" in context
        assert "Earlier in this conversation" not in context
        assert _logged(caplog, logging.ERROR, "keeping all 6 turns verbatim")

    def test_empty_summary_keeps_all_turns(self, caplog):
        caplog.set_level(logging.DEBUG)
        summarizer = ScriptedSummarizer(["   \n"])
        conv = _conversation(summarizer=summarizer)
        _fill(conv, 6)
        context = conv.get_context()
        assert conv.get_turn_count() == 6
        assert "turn0-" in context
        assert "Earlier in this conversation" not in context
        assert _logged(caplog, logging.WARNING, "empty summary")

    def test_no_summarizer_keeps_all_turns(self, caplog):
        caplog.set_level(logging.DEBUG)
        conv = _conversation()  # summarizer=None
        _fill(conv, 6)
        context = conv.get_context()
        assert conv.get_turn_count() == 6
        assert "turn0-" in context and "turn5-" in context
        assert "Earlier in this conversation" not in context
        assert _logged(caplog, logging.WARNING, "no summarizer")


# ---------------------------------------------------------------------------
# Config wiring & package exports
# ---------------------------------------------------------------------------


class TestYamlWiring:
    def test_config_loads_context_section(self, monkeypatch):
        monkeypatch.chdir(REPO_ROOT)
        config = Config()
        context = config.retrieve.context
        assert isinstance(context, ContextConfig)
        assert context.max_context_tokens == 65536
        assert context.max_history_turns == 20
        assert context.compaction_threshold == 0.8
        assert context.compaction_keep_recent == 5


class TestPackageExports:
    def test_retrieve_reexports_conversation_symbols(self):
        import rag_system.retrieve as retrieve_pkg
        import rag_system.retrieve.agent as agent_pkg

        assert retrieve_pkg.Conversation is Conversation
        assert agent_pkg.estimate_tokens is estimate_tokens
