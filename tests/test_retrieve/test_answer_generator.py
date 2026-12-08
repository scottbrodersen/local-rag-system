"""Tests for :class:`AnswerAgent`, :class:`AnswerResponse`, and the
``LLMConfig`` addition (including streaming support).

All tests are unit tests: Qdrant and the embedder are mocked (the same
fakes ``test_hybrid_search.py`` uses), and the OpenAI chat client is
replaced by a scripted stand-in — no network, no model, no disk.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import openai
import pytest

from rag_system.config import (
    Config,
    ContextConfig,
    LLMConfig,
    RetrievalConfig,
    SearchConfig,
)
from rag_system.ingest.embedding.embedder import EmbeddingResult
from rag_system.retrieve.agent.answer_generator import (
    LLM_UNAVAILABLE_MESSAGE,
    NO_INFO_MESSAGE,
    AnswerAgent,
    AnswerResponse,
)
from rag_system.retrieve.agent.conversation import COMPACTED_INTRO, Conversation
from rag_system.retrieve.agent.prompt_builder import (
    CONVERSATION_HEADER,
    SYSTEM_INSTRUCTIONS,
    PromptBuilder,
)
from rag_system.retrieve.search.errors import EmbeddingError, VectorStoreError
from rag_system.retrieve.search.models import SearchResult

REPO_ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Scripted stand-in for :class:`Embedder` (no network calls)."""

    def __init__(
        self,
        dense: list[float] | None = None,
        sparse: dict[str, float] | None = None,
    ) -> None:
        self.dense = [0.1, 0.2] if dense is None else dense
        self.sparse = sparse
        self.calls: list[list[str]] = []

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        self.calls.append(list(texts))
        return EmbeddingResult(
            dense_vectors=[self.dense],
            sparse_vectors=[dict(self.sparse) if self.sparse else {}],
        )


class FailingEmbedder:
    """Embedder that always raises, simulating a dead embedding server."""

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        raise RuntimeError("embedding server unavailable")


class StubStore:
    """Scripted stand-in for :class:`QdrantStore` (mocks Qdrant)."""

    def __init__(
        self,
        dense_hits: Sequence[object] = (),
        sparse_hits: Sequence[object] = (),
        dense_error: Exception | None = None,
        sparse_error: Exception | None = None,
    ) -> None:
        self.dense_hits = list(dense_hits)
        self.sparse_hits = list(sparse_hits)
        self.dense_error = dense_error
        self.sparse_error = sparse_error

    def query_dense(self, vector, limit: int = 10):
        if self.dense_error is not None:
            raise self.dense_error
        return SimpleNamespace(points=list(self.dense_hits))

    def query_sparse(self, vector, limit: int = 10):
        if self.sparse_error is not None:
            raise self.sparse_error
        return SimpleNamespace(points=list(self.sparse_hits))


def _hit(
    chunk_id: str,
    score: float,
    text: str = "chunk text",
    file_path: str = "doc.pdf",
    page_number: int = 1,
) -> SimpleNamespace:
    """Build a stand-in for a Qdrant ``ScoredPoint``."""
    return SimpleNamespace(
        id=chunk_id, score=score,
        payload={"text": text, "file_path": file_path, "page_number": page_number},
    )


def _completion(content: str | None) -> SimpleNamespace:
    """Build a stand-in for an OpenAI chat completion response."""
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))]
    )


def _delta_chunk(content: str | None) -> SimpleNamespace:
    """Build a stand-in for one streamed ``ChatCompletionChunk``."""
    return SimpleNamespace(
        choices=[SimpleNamespace(delta=SimpleNamespace(content=content))]
    )


class FakeLLMClient:
    """Scripted stand-in for the OpenAI chat client (no network calls).

    Records every ``create`` call's kwargs.  Returns queued responses
    in order (falling back to a default answer) or raises *error* to
    simulate a dead LLM.  A queued response that is a ``list[str]`` is
    delivered as one streamed chunk per element (and a ``str`` as a
    single chunk) when the call uses ``stream=True``; non-streaming
    calls always receive a whole completion (list responses are joined).
    """

    def __init__(
        self,
        responses: list[str | list[str] | None] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.responses = list(responses or [])
        self.error = error
        self.calls: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        if self.error is not None:
            raise self.error
        response = self.responses.pop(0) if self.responses else "default answer"
        if kwargs.get("stream"):
            parts = response if isinstance(response, list) else [response]
            return iter(_delta_chunk(part) for part in parts)
        content = response if isinstance(response, str) else "".join(response)
        return _completion(content)


class FakeReranker:
    """Scripted stand-in for the optional re-ranker."""

    def __init__(self, results: list[SearchResult] | None = None) -> None:
        self.results = results
        self.calls: list[tuple[str, list[SearchResult]]] = []

    def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
        self.calls.append((query, list(results)))
        if self.results is not None:
            return list(self.results)
        return list(reversed(results))


def _config(**overrides) -> RetrievalConfig:
    kwargs = {
        "llm": LLMConfig(
            api_url="http://fake-llm:9931/v1",
            model="test-chat-model",
            max_tokens=128,
            temperature=0.1,
        ),
        "search": SearchConfig(top_k_dense=10, top_k_sparse=10, final_k=5),
        "context": ContextConfig(
            max_history_turns=100, compaction_threshold=0.5, compaction_keep_recent=2
        ),
    }
    kwargs.update(overrides)
    return RetrievalConfig(**kwargs)


def _hits() -> list[SimpleNamespace]:
    """Three dense hits across two files (one page repeated)."""
    return [
        _hit("c1", 0.9, text="Paris is the capital of France.", file_path="geo.pdf", page_number=3),
        _hit("c2", 0.8, text="France borders Spain.", file_path="geo.pdf", page_number=3),
        _hit("c3", 0.6, text="Berlin is the capital of Germany.", file_path="history.pdf", page_number=12),
    ]


def _agent(
    llm: FakeLLMClient | None = None,
    store: StubStore | None = None,
    embedder=None,
    config: RetrievalConfig | None = None,
    conversation: Conversation | None = None,
    reranker: FakeReranker | None = None,
) -> AnswerAgent:
    return AnswerAgent(
        store=store or StubStore(dense_hits=_hits()),
        config=config or _config(),
        embedder=embedder or FakeEmbedder(),
        conversation=conversation,
        llm_client=llm,  # None → the agent creates a real OpenAI client
        reranker=reranker,
    )


def _search_result(
    chunk_id: str = "c1",
    text: str = "chunk text",
    file_path: str = "doc.pdf",
    page_number: int = 1,
    rrf_score: float = 0.1,
    dense_score: float | None = None,
    sparse_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        chunk_text=text,
        file_path=file_path,
        page_number=page_number,
        rrf_score=rrf_score,
        dense_score=dense_score,
        sparse_score=sparse_score,
    )


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------


class TestConstruction:
    def test_injected_llm_client_is_used(self):
        llm = FakeLLMClient()
        agent = _agent(llm=llm)
        assert agent._llm_client is llm

    def test_default_llm_client_is_openai_pointed_at_config_url(self):
        agent = _agent()
        assert isinstance(agent._llm_client, openai.OpenAI)
        assert str(agent._llm_client.base_url).rstrip("/") == "http://fake-llm:9931/v1"

    def test_default_conversation_is_created(self):
        agent = _agent()
        assert isinstance(agent.conversation, Conversation)
        assert agent.conversation.get_turn_count() == 0

    def test_provided_conversation_is_used(self):
        conversation = Conversation(ContextConfig(), 4096)
        agent = _agent(conversation=conversation)
        assert agent.conversation is conversation

    def test_default_conversation_uses_configured_context_window(self):
        config = _config()
        config.context.max_context_tokens = 77
        agent = _agent(config=config)
        assert agent.conversation._max_tokens == 77

    def test_default_conversation_wired_to_llm_summarizer(self):
        # A 200-token window with a 0.5 threshold compacts past 400
        # chars.  Four 120-char turns (~504 rendered chars) exceed it,
        # while the post-compaction context (summary + 2 kept turns + the
        # new exchange, ~355 chars) stays under it — so exactly one
        # compaction LLM call happens, followed by the generation call.
        config = _config()
        config.context.max_context_tokens = 200
        llm = FakeLLMClient(responses=["summary of old turns", "the answer"])
        agent = _agent(llm=llm, config=config)
        for i in range(4):
            role = "user" if i % 2 == 0 else "assistant"
            agent.conversation.add_turn(role, f"turn{i}-" + "x" * (120 - len(f"turn{i}-")))

        response = agent.answer("What now?")

        assert response.answer == "the answer"
        assert len(llm.calls) == 2
        compaction_prompt = llm.calls[0]["messages"][0]["content"]
        assert compaction_prompt.startswith("Summarize the following conversation turns.")
        assert "Turn 1 (User):" in compaction_prompt
        assert "Turn 2 (Assistant):" in compaction_prompt
        # The compaction prompt folds in the previous (empty) summary and
        # the generation prompt is the second call.
        assert llm.calls[1]["messages"][0]["content"].startswith(SYSTEM_INSTRUCTIONS)
        # Compaction folded the older turns into the summary; the recent
        # turns and the new exchange remain verbatim.
        context = agent.conversation.get_context()
        assert context.startswith(COMPACTED_INTRO)
        assert "summary of old turns" in context
        assert "turn2-" in context and "turn3-" in context
        assert "User: What now?" in context
        assert "Assistant: the answer" in context
        assert agent.conversation.get_turn_count() == 4


# ---------------------------------------------------------------------------
# answer() — happy path
# ---------------------------------------------------------------------------


class TestAnswerHappyPath:
    def test_returns_llm_answer(self):
        llm = FakeLLMClient(responses=["Paris is the capital of France."])
        response = _agent(llm=llm).answer("What is the capital of France?")
        assert response.answer == "Paris is the capital of France."
        assert isinstance(response, AnswerResponse)

    def test_answer_text_is_stripped(self):
        llm = FakeLLMClient(responses=["  padded answer  \n"])
        response = _agent(llm=llm).answer("Q?")
        assert response.answer == "padded answer"

    def test_llm_receives_prompt_as_single_user_message(self):
        llm = FakeLLMClient(responses=["A"])
        _agent(llm=llm).answer("What is the capital of France?")
        (call,) = llm.calls
        assert call["messages"] == [
            {"role": "user", "content": call["messages"][0]["content"]}
        ]
        prompt = call["messages"][0]["content"]
        assert prompt.startswith(SYSTEM_INSTRUCTIONS)
        assert "Paris is the capital of France." in prompt
        assert "[Source: geo.pdf, page 3]" in prompt
        assert "[Source: history.pdf, page 12]" in prompt
        assert prompt.rstrip().endswith("What is the capital of France?")

    def test_llm_called_with_configured_parameters(self):
        llm = FakeLLMClient(responses=["A"])
        _agent(llm=llm).answer("Q?")
        (call,) = llm.calls
        assert call["model"] == "test-chat-model"
        assert call["temperature"] == 0.1
        assert call["max_tokens"] == 128
        # Answer generation streams the completion.
        assert call["stream"] is True

    def test_sources_deduplicated_by_file_and_page_in_ranked_order(self):
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm).answer("Q?")
        # Confidence is the RRF ratio vs. the top result (rrf_k=10):
        # c1 is top → 1.0; c3 (rank 3) → (1/13) / (1/11) = 11/13.
        assert response.sources == [
            {"file_path": "geo.pdf", "page_number": 3, "confidence": 1.0},
            {"file_path": "history.pdf", "page_number": 12, "confidence": round(11 / 13, 4)},
        ]

    def test_overall_confidence_is_mean_of_source_confidences(self):
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm).answer("Q?")
        assert response.confidence == round((1.0 + round(11 / 13, 4)) / 2, 4)

    def test_confidence_is_relative_rrf_ratio_for_all_chunks(self):
        store = StubStore(
            dense_hits=[
                _hit("c1", 0.9, text="alpha", file_path="a.pdf", page_number=1)
            ],
            sparse_hits=[
                # c0 tops the sparse leg (rank 1 → 1/11, same as c1's
                # dense rank 1) so that c2 (rank 2 → 1/12) has a lower
                # RRF score than the top result.
                _hit("c0", 0.8, text="zero", file_path="z.pdf", page_number=1),
                _hit("c2", 0.5, text="bravo", file_path="b.pdf", page_number=7),
            ],
        )
        # A non-empty sparse vector so the sparse leg actually runs.
        embedder = FakeEmbedder(sparse={"alpha": 1.0})
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm, store=store, embedder=embedder).answer("Q?")
        by_file = {s["file_path"]: s for s in response.sources}
        # c1 and c0 tie for the top RRF score → ratio 1.0, regardless of
        # which leg found them (the raw cosine is not used).
        assert by_file["a.pdf"]["confidence"] == 1.0
        assert by_file["z.pdf"]["confidence"] == 1.0
        # c2 was found only by the sparse leg → RRF ratio vs. the top
        # result: (1/12) / (1/11) = 11/12.
        assert by_file["b.pdf"]["confidence"] == round((1 / 12) / (1 / 11), 4)

    def test_dense_cosine_scores_do_not_affect_confidence(self):
        # Same relative ranking, very different cosine scales: the
        # confidence must come from the RRF ratio, not the cosine, so
        # it is comparable across answers and embedding models.
        store = StubStore(
            dense_hits=[
                _hit("c1", 0.95, text="high", file_path="h.pdf", page_number=1),
                _hit("c2", 0.3, text="low", file_path="l.pdf", page_number=2),
            ],
        )
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm, store=store).answer("Q?")
        by_file = {s["file_path"]: s for s in response.sources}
        assert by_file["h.pdf"]["confidence"] == 1.0
        assert by_file["l.pdf"]["confidence"] == round((1 / 12) / (1 / 11), 4)

    def test_negative_dense_score_does_not_zero_the_confidence(self):
        # Qdrant's Cosine similarity can be negative; the top-ranked
        # chunk's confidence must still be the RRF ratio (1.0), not a
        # clamped cosine (0.0).
        store = StubStore(
            dense_hits=[
                _hit("c1", -0.2, text="neg", file_path="n.pdf", page_number=1),
                _hit("c2", 0.4, text="low", file_path="l.pdf", page_number=2),
            ],
        )
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm, store=store).answer("Q?")
        by_file = {s["file_path"]: s for s in response.sources}
        assert by_file["n.pdf"]["confidence"] == 1.0
        assert by_file["l.pdf"]["confidence"] == round((1 / 12) / (1 / 11), 4)
        assert response.confidence == round((1.0 + round((1 / 12) / (1 / 11), 4)) / 2, 4)

    def test_search_results_attached_to_response(self):
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm).answer("What is the capital?")
        assert response.search_results.query == "What is the capital?"
        assert response.search_results.count == 3
        assert [item.chunk_id for item in response.search_results.items] == [
            "c1",
            "c2",
            "c3",
        ]

    def test_conversation_updated_with_user_and_assistant_turns(self):
        llm = FakeLLMClient(responses=["The answer."])
        agent = _agent(llm=llm)
        agent.answer("The question?")
        assert agent.conversation.get_turn_count() == 2
        context = agent.conversation.get_context()
        assert "User: The question?" in context
        assert "Assistant: The answer." in context

    def test_follow_up_prompt_includes_previous_exchange(self):
        llm = FakeLLMClient(responses=["First answer.", "Second answer."])
        agent = _agent(llm=llm)
        agent.answer("First question?")
        agent.answer("Second question?")
        second_prompt = llm.calls[1]["messages"][0]["content"]
        assert CONVERSATION_HEADER in second_prompt
        assert "User: First question?" in second_prompt
        assert "Assistant: First answer." in second_prompt

    def test_prompt_matches_prompt_builder_output(self):
        llm = FakeLLMClient(responses=["A"])
        agent = _agent(llm=llm)
        agent.answer("Q?")
        prompt = llm.calls[0]["messages"][0]["content"]
        expected = PromptBuilder(agent._config).build_answer_prompt(
            "Q?", agent._searcher.search("Q?").items, ""
        )
        assert prompt == expected


# ---------------------------------------------------------------------------
# answer() — empty search results
# ---------------------------------------------------------------------------


class TestNoResults:
    def test_returns_no_info_message_without_llm_call(self):
        llm = FakeLLMClient()
        store = StubStore()  # no hits on either leg
        response = _agent(llm=llm, store=store).answer("Unanswerable?")
        assert response.answer == NO_INFO_MESSAGE
        assert response.sources == []
        assert response.confidence == 0.0
        assert llm.calls == []

    def test_no_info_response_keeps_empty_search_results(self):
        llm = FakeLLMClient()
        response = _agent(llm=llm, store=StubStore()).answer("Unanswerable?")
        assert response.search_results.is_empty
        assert response.search_results.query == "Unanswerable?"

    def test_no_turn_recorded_on_no_info(self):
        agent = _agent(llm=FakeLLMClient(), store=StubStore())
        agent.answer("Unanswerable?")
        assert agent.conversation.get_turn_count() == 0

    def test_blank_query_returns_no_info(self):
        llm = FakeLLMClient()
        response = _agent(llm=llm, store=StubStore(dense_hits=_hits())).answer("   ")
        assert response.answer == NO_INFO_MESSAGE
        assert llm.calls == []


# ---------------------------------------------------------------------------
# answer() — LLM failures
# ---------------------------------------------------------------------------


class TestLLMFailure:
    def test_openai_error_returns_unavailable_message(self):
        llm = FakeLLMClient(error=openai.OpenAIError("connection refused"))
        response = _agent(llm=llm).answer("Q?")
        assert response.answer == LLM_UNAVAILABLE_MESSAGE
        assert response.sources == []
        assert response.confidence == 0.0

    def test_api_connection_error_is_caught(self):
        request = SimpleNamespace(headers={})
        llm = FakeLLMClient(
            error=openai.APIConnectionError(request=request)
        )
        response = _agent(llm=llm).answer("Q?")
        assert response.answer == LLM_UNAVAILABLE_MESSAGE

    def test_unavailable_response_keeps_search_results(self):
        llm = FakeLLMClient(error=openai.OpenAIError("down"))
        response = _agent(llm=llm).answer("Q?")
        assert response.search_results.count == 3

    def test_empty_completion_returns_unavailable_message(self):
        llm = FakeLLMClient(responses=[""])
        response = _agent(llm=llm).answer("Q?")
        assert response.answer == LLM_UNAVAILABLE_MESSAGE
        assert response.confidence == 0.0

    def test_whitespace_completion_returns_unavailable_message(self):
        llm = FakeLLMClient(responses=["   \n\t "])
        response = _agent(llm=llm).answer("Q?")
        assert response.answer == LLM_UNAVAILABLE_MESSAGE

    def test_no_choices_returns_unavailable_message(self):
        llm = FakeLLMClient()

        def _no_choices(**kwargs):
            llm.calls.append(kwargs)
            # A streamed event with no choices (skipped by the agent),
            # so the completion comes out empty.
            return iter([SimpleNamespace(choices=[])])

        llm.chat.completions.create = _no_choices  # type: ignore[method-assign]
        response = _agent(llm=llm).answer("Q?")
        assert response.answer == LLM_UNAVAILABLE_MESSAGE

    def test_no_turn_recorded_on_llm_failure(self):
        agent = _agent(llm=FakeLLMClient(error=openai.OpenAIError("down")))
        agent.answer("Q?")
        assert agent.conversation.get_turn_count() == 0


# ---------------------------------------------------------------------------
# answer() — search infrastructure errors propagate
# ---------------------------------------------------------------------------


class TestSearchErrorsPropagate:
    def test_embedding_failure_raises_embedding_error(self):
        llm = FakeLLMClient()
        agent = _agent(llm=llm, embedder=FailingEmbedder())
        with pytest.raises(EmbeddingError):
            agent.answer("Q?")
        assert llm.calls == []
        assert agent.conversation.get_turn_count() == 0

    def test_dense_store_failure_raises_vector_store_error(self):
        llm = FakeLLMClient()
        store = StubStore(dense_error=ValueError("collection not found"))
        agent = _agent(llm=llm, store=store)
        with pytest.raises(VectorStoreError) as excinfo:
            agent.answer("Q?")
        assert excinfo.value.leg == "dense"
        assert llm.calls == []

    def test_sparse_store_failure_raises_vector_store_error(self):
        # A non-empty sparse vector so the sparse leg actually runs.
        embedder = FakeEmbedder(sparse={"q": 1.0})
        llm = FakeLLMClient()
        store = StubStore(sparse_error=RuntimeError("qdrant closed"))
        agent = _agent(llm=llm, store=store, embedder=embedder)
        with pytest.raises(VectorStoreError) as excinfo:
            agent.answer("Q?")
        assert excinfo.value.leg == "sparse"
        assert llm.calls == []


# ---------------------------------------------------------------------------
# answer() — optional reranker
# ---------------------------------------------------------------------------


class TestReranker:
    def test_reranker_called_with_query_and_items(self):
        reranker = FakeReranker()
        llm = FakeLLMClient(responses=["A"])
        agent = _agent(llm=llm, reranker=reranker)
        agent.answer("Q?")
        (query, items) = reranker.calls[0]
        assert query == "Q?"
        assert [item.chunk_id for item in items] == ["c1", "c2", "c3"]

    def test_reranker_reordering_flows_into_prompt_and_sources(self):
        # Reranker reverses the order: c3 (history.pdf p12) comes first.
        reranker = FakeReranker()
        llm = FakeLLMClient(responses=["A"])
        agent = _agent(llm=llm, reranker=reranker)
        response = agent.answer("Q?")
        prompt = llm.calls[0]["messages"][0]["content"]
        assert prompt.index("Berlin is the capital of Germany.") < prompt.index(
            "Paris is the capital of France."
        )
        assert response.sources[0]["file_path"] == "history.pdf"
        assert response.search_results.items[0].chunk_id == "c3"
        # The re-wrapped results keep the original query.
        assert response.search_results.query == "Q?"

    def test_reranker_filtering_can_empty_the_results(self):
        reranker = FakeReranker(results=[])
        llm = FakeLLMClient(responses=["A"])
        agent = _agent(llm=llm, reranker=reranker)
        response = agent.answer("Q?")
        # Nothing left to ground an answer in → no-info fallback, no LLM
        # generation call.
        assert response.answer == NO_INFO_MESSAGE
        assert llm.calls == []
        assert agent.conversation.get_turn_count() == 0

    def test_reranked_chunks_use_rerank_relevance_as_confidence(self):
        class ScoringReranker:
            """Assigns each chunk an LLM relevance (0.0–1.0)."""

            def __init__(self) -> None:
                self.calls: list[tuple[str, list[SearchResult]]] = []

            def rerank(self, query: str, results: list[SearchResult]) -> list[SearchResult]:
                self.calls.append((query, list(results)))
                scores = [0.9, 0.5, 0.2]
                return [
                    replace(item, rerank_score=score)
                    for item, score in zip(results, scores)
                ]

        reranker = ScoringReranker()
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm, reranker=reranker).answer("Q?")
        # Confidence is the re-ranker's relevance, not the RRF ratio or
        # the cosine (c1: cosine 0.9, RRF ratio 1.0 → 0.9 either way is
        # ambiguous, but c3 disambiguates: RRF ratio 11/13 ≈ 0.8462,
        # cosine 0.6, re-rank relevance 0.2).
        assert response.sources == [
            {"file_path": "geo.pdf", "page_number": 3, "confidence": 0.9},
            {"file_path": "history.pdf", "page_number": 12, "confidence": 0.2},
        ]
        assert response.confidence == round((0.9 + 0.2) / 2, 4)

    def test_reranker_fallback_without_scores_uses_rrf_ratio(self):
        # FakeReranker reverses the order but leaves rerank_score
        # unset (like the LLM-reranker's error fallback) → confidence
        # falls back to the RRF ratio on the same relative scale.
        reranker = FakeReranker()
        llm = FakeLLMClient(responses=["A"])
        response = _agent(llm=llm, reranker=reranker).answer("Q?")
        assert [s["file_path"] for s in response.sources] == [
            "history.pdf",
            "geo.pdf",
        ]
        # Reversed order: c3 first (rank 3 → 11/13); the geo.pdf source is
        # c2 (rank 2 → 11/12) — c1 is deduplicated away behind it.
        assert response.sources[0]["confidence"] == round(11 / 13, 4)
        assert response.sources[1]["confidence"] == round(11 / 12, 4)

    def test_no_reranker_by_default(self):
        llm = FakeLLMClient(responses=["A"])
        agent = _agent(llm=llm)
        agent.answer("Q?")
        prompt = llm.calls[0]["messages"][0]["content"]
        # All three chunks appear, in the original RRF order.
        assert (
            prompt.index("Paris is the capital of France.")
            < prompt.index("France borders Spain.")
            < prompt.index("Berlin is the capital of Germany.")
        )


# ---------------------------------------------------------------------------
# answer_stream()
# ---------------------------------------------------------------------------


class TestAnswerStream:
    def test_yields_text_chunks_then_final_response(self):
        llm = FakeLLMClient(responses=[["Paris", " is the", " capital of France."]])
        items = list(_agent(llm=llm).answer_stream("What is the capital of France?"))
        # Everything before the last item is a text chunk, in arrival
        # order; the last item is the final AnswerResponse.
        assert all(isinstance(item, str) for item in items[:-1])
        assert items[:-1] == ["Paris", " is the", " capital of France."]
        response = items[-1]
        assert isinstance(response, AnswerResponse)
        assert response.answer == "Paris is the capital of France."

    def test_llm_called_with_stream_true(self):
        llm = FakeLLMClient(responses=["A"])
        list(_agent(llm=llm).answer_stream("Q?"))
        (call,) = llm.calls
        assert call["stream"] is True
        assert call["model"] == "test-chat-model"
        assert call["temperature"] == 0.1
        assert call["max_tokens"] == 128
        assert call["messages"] == [{"role": "user", "content": call["messages"][0]["content"]}]

    def test_answer_delegates_to_answer_stream(self):
        llm = FakeLLMClient(responses=[["The ", "answer."]])
        response = _agent(llm=llm).answer("Q?")
        # One (streamed) LLM call; the answer is the joined chunks.
        assert len(llm.calls) == 1
        assert llm.calls[0]["stream"] is True
        assert response.answer == "The answer."

    def test_answer_and_answer_stream_agree(self):
        def _make() -> tuple[AnswerAgent, FakeLLMClient]:
            llm = FakeLLMClient(responses=["A"])
            return _agent(llm=llm), llm

        agent, _ = _make()
        via_answer = agent.answer("Q?")
        agent, _ = _make()
        items = list(agent.answer_stream("Q?"))
        via_stream = items[-1]
        assert via_answer.answer == via_stream.answer
        assert via_answer.sources == via_stream.sources
        assert via_answer.confidence == via_stream.confidence
        assert via_answer.degraded == via_stream.degraded
        assert via_answer.search_results == via_stream.search_results

    def test_no_results_yields_only_no_info_response(self):
        llm = FakeLLMClient()
        items = list(_agent(llm=llm, store=StubStore()).answer_stream("Unanswerable?"))
        # No text chunks — just the fallback response (the console
        # prints it in one piece).
        assert len(items) == 1
        response = items[0]
        assert isinstance(response, AnswerResponse)
        assert response.answer == NO_INFO_MESSAGE
        assert response.sources == []
        # No-info is a complete answer, not a failure.
        assert response.degraded is False
        assert llm.calls == []

    def test_reranker_filtering_all_yields_only_no_info_response(self):
        reranker = FakeReranker(results=[])
        llm = FakeLLMClient(responses=["A"])
        items = list(_agent(llm=llm, reranker=reranker).answer_stream("Q?"))
        assert len(items) == 1
        assert items[0].answer == NO_INFO_MESSAGE
        assert llm.calls == []

    def test_llm_error_before_stream_yields_only_unavailable_response(self):
        llm = FakeLLMClient(error=openai.OpenAIError("connection refused"))
        agent = _agent(llm=llm)
        items = list(agent.answer_stream("Q?"))
        assert len(items) == 1
        assert items[0].answer == LLM_UNAVAILABLE_MESSAGE
        assert items[0].degraded is True
        assert agent.conversation.get_turn_count() == 0

    def test_mid_stream_error_yields_partial_chunks_then_unavailable(self):
        llm = FakeLLMClient()

        def _partial_stream(**kwargs):
            llm.calls.append(kwargs)
            yield _delta_chunk("Part")
            raise openai.OpenAIError("connection lost")

        llm.chat.completions.create = _partial_stream  # type: ignore[method-assign]
        agent = _agent(llm=llm)
        items = list(agent.answer_stream("Q?"))
        assert items[0] == "Part"
        response = items[-1]
        assert isinstance(response, AnswerResponse)
        assert response.answer == LLM_UNAVAILABLE_MESSAGE
        assert response.sources == []
        # Marked degraded so the console can surface the failure.
        assert response.degraded is True
        # A failed answer records no turn.
        assert agent.conversation.get_turn_count() == 0

    def test_empty_stream_yields_only_unavailable_response(self):
        llm = FakeLLMClient()

        def _empty_stream(**kwargs):
            llm.calls.append(kwargs)
            return iter(())

        llm.chat.completions.create = _empty_stream  # type: ignore[method-assign]
        agent = _agent(llm=llm)
        items = list(agent.answer_stream("Q?"))
        assert len(items) == 1
        assert items[0].answer == LLM_UNAVAILABLE_MESSAGE
        assert items[0].degraded is True
        assert agent.conversation.get_turn_count() == 0

    def test_whitespace_only_stream_yields_unavailable_response(self):
        llm = FakeLLMClient(responses=[["   ", "\n\t"]])
        agent = _agent(llm=llm)
        items = list(agent.answer_stream("Q?"))
        assert items[-1].answer == LLM_UNAVAILABLE_MESSAGE
        assert items[-1].degraded is True
        assert agent.conversation.get_turn_count() == 0

    def test_none_deltas_and_choiceless_events_are_skipped(self):
        llm = FakeLLMClient()

        def _noisy_stream(**kwargs):
            llm.calls.append(kwargs)
            yield _delta_chunk(None)  # role/finish events carry no content
            yield SimpleNamespace(choices=[])  # e.g. final usage event
            yield _delta_chunk("Hello")
            yield _delta_chunk(None)

        llm.chat.completions.create = _noisy_stream  # type: ignore[method-assign]
        items = list(_agent(llm=llm).answer_stream("Q?"))
        assert items[:-1] == ["Hello"]
        assert items[-1].answer == "Hello"

    def test_conversation_updated_with_full_answer(self):
        llm = FakeLLMClient(responses=[["The ", "answer."]])
        agent = _agent(llm=llm)
        list(agent.answer_stream("The question?"))
        assert agent.conversation.get_turn_count() == 2
        context = agent.conversation.get_context()
        assert "User: The question?" in context
        assert "Assistant: The answer." in context

    def test_sources_and_confidence_on_final_response(self):
        llm = FakeLLMClient(responses=[["A"]])
        items = list(_agent(llm=llm).answer_stream("Q?"))
        response = items[-1]
        assert response.sources == [
            {"file_path": "geo.pdf", "page_number": 3, "confidence": 1.0},
            {"file_path": "history.pdf", "page_number": 12, "confidence": round(11 / 13, 4)},
        ]
        assert response.confidence == round((1.0 + round(11 / 13, 4)) / 2, 4)
        assert response.search_results.count == 3
        # A completed answer is not degraded.
        assert response.degraded is False

    def test_search_infrastructure_errors_propagate(self):
        agent = _agent(llm=FakeLLMClient(), embedder=FailingEmbedder())
        with pytest.raises(EmbeddingError):
            list(agent.answer_stream("Q?"))

        store = StubStore(dense_error=ValueError("collection not found"))
        agent = _agent(llm=FakeLLMClient(), store=store)
        with pytest.raises(VectorStoreError) as excinfo:
            list(agent.answer_stream("Q?"))
        assert excinfo.value.leg == "dense"


# ---------------------------------------------------------------------------
# AnswerResponse model
# ---------------------------------------------------------------------------


class TestAnswerResponseModel:
    def test_defaults(self):
        response = AnswerResponse(answer="A")
        assert response.sources == []
        assert response.confidence == 0.0
        assert response.search_results.is_empty
        assert response.degraded is False

    def test_default_search_results_are_not_shared(self):
        first = AnswerResponse(answer="A")
        second = AnswerResponse(answer="B")
        first.search_results.items.append(_search_result())
        assert second.search_results.items == []


# ---------------------------------------------------------------------------
# LLMConfig (added to rag_system/config.py)
# ---------------------------------------------------------------------------


class TestLLMConfig:
    def test_defaults_match_plan(self):
        llm = LLMConfig()
        assert llm.api_url == "http://localhost:9931/v1"
        assert llm.model == "chat-model"
        assert llm.max_tokens == 8192
        assert llm.temperature == 0.1

    def test_retrieval_config_has_llm_section(self):
        assert isinstance(RetrievalConfig().llm, LLMConfig)

    def test_max_tokens_must_be_positive(self):
        with pytest.raises(ValueError, match="max_tokens"):
            LLMConfig(max_tokens=0)

    def test_temperature_must_be_in_range(self):
        with pytest.raises(ValueError, match="temperature"):
            LLMConfig(temperature=-0.1)
        with pytest.raises(ValueError, match="temperature"):
            LLMConfig(temperature=2.1)

    def test_repo_config_yaml_llm_section_parses(self):
        config = Config.from_file(REPO_ROOT / "config.yaml")
        assert config.retrieve.llm.model == "chat-model"
        assert config.retrieve.llm.max_tokens == 8192
        assert config.retrieve.llm.temperature == 0.1


# ---------------------------------------------------------------------------
# Package exports
# ---------------------------------------------------------------------------


class TestPackageExports:
    def test_agent_package_reexports_answer_agent(self):
        import rag_system.retrieve.agent as agent_pkg

        assert agent_pkg.AnswerAgent is AnswerAgent
        assert agent_pkg.AnswerResponse is AnswerResponse

    def test_retrieve_package_reexports_answer_agent(self):
        import rag_system.retrieve as retrieve_pkg

        assert retrieve_pkg.AnswerAgent is AnswerAgent
        assert retrieve_pkg.AnswerResponse is AnswerResponse
