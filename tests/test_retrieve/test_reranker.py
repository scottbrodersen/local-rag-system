"""Tests for :class:`LLMReranker`.

All tests are unit tests: the OpenAI chat client is replaced by a
scripted stand-in — no network, no model, no disk.  The integration
section wires a real :class:`LLMReranker` (still with a fake LLM
client) into :class:`AnswerAgent` to verify the two modules compose
through the ``Reranker`` protocol.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from types import SimpleNamespace

import openai

from rag_system.config import ContextConfig, LLMConfig, RetrievalConfig, SearchConfig
from rag_system.ingest.embedding.embedder import EmbeddingResult
from rag_system.retrieve.agent.answer_generator import NO_INFO_MESSAGE, AnswerAgent
from rag_system.retrieve.search.models import SearchResult
from rag_system.retrieve.search.reranker import LLMReranker


# ---------------------------------------------------------------------------
# Fakes / helpers
# ---------------------------------------------------------------------------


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

    Records every ``create`` call's kwargs.  Returns queued completions
    in order (falling back to a default answer) or raises *error* to
    simulate a dead LLM.  Calls with ``stream=True`` receive the queued
    completion as a single streamed chunk (the agent's answer generation
    streams; the reranker's call does not).
    """

    def __init__(
        self,
        responses: list[str | None] | None = None,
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
        content = self.responses.pop(0) if self.responses else "default answer"
        if kwargs.get("stream"):
            return iter([_delta_chunk(content)])
        return _completion(content)


def _search_result(
    chunk_id: str = "c1",
    text: str = "chunk text",
    file_path: str = "doc.pdf",
    page_number: int = 1,
    rrf_score: float = 0.1,
    dense_score: float | None = None,
    sparse_score: float | None = None,
    rerank_score: float | None = None,
) -> SearchResult:
    return SearchResult(
        chunk_id=chunk_id,
        chunk_text=text,
        file_path=file_path,
        page_number=page_number,
        rrf_score=rrf_score,
        dense_score=dense_score,
        sparse_score=sparse_score,
        rerank_score=rerank_score,
    )


def _results() -> list[SearchResult]:
    """Three RRF-ranked candidates (c1 > c2 > c3)."""
    return [
        _search_result("c1", text="Paris is the capital of France.", rrf_score=0.19),
        _search_result("c2", text="France borders Spain.", rrf_score=0.14),
        _search_result("c3", text="Berlin is the capital of Germany.", rrf_score=0.09),
    ]


def _reranker(
    llm: FakeLLMClient | None = None,
    config: SearchConfig | None = None,
    model: str = "test-rerank-model",
) -> LLMReranker:
    return LLMReranker(
        llm or FakeLLMClient(), model, config or SearchConfig(min_confidence=0.3)
    )


def _ranking(*pairs: tuple[int, float]) -> str:
    """Render a relevance array as the JSON the LLM is asked to emit."""
    return json.dumps(
        [{"chunk_index": index, "relevance": relevance} for index, relevance in pairs]
    )


# ---------------------------------------------------------------------------
# Prompt & LLM call
# ---------------------------------------------------------------------------


class TestPromptAndCall:
    def test_prompt_contains_query_chunks_and_format_instruction(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.9))])
        _reranker(llm).rerank("What is the capital of France?", _results())
        (call,) = llm.calls
        prompt = call["messages"][0]["content"]
        assert "You are a relevance scorer." in prompt
        assert "User Query: What is the capital of France?" in prompt
        # One "Chunk N:" block per candidate, in input order, each
        # followed by its text.
        assert "Chunk 1:\nParis is the capital of France." in prompt
        assert "Chunk 2:\nFrance borders Spain." in prompt
        assert "Chunk 3:\nBerlin is the capital of Germany." in prompt
        assert (
            prompt.index("Chunk 1:")
            < prompt.index("Chunk 2:")
            < prompt.index("Chunk 3:")
        )
        # The JSON contract, including the 0-based index mapping.
        assert '[{"chunk_index": 0, "relevance": 0.85}, ...]' in prompt
        assert "Chunk 1 is chunk_index 0" in prompt

    def test_hostile_query_with_format_specifiers_does_not_raise(self):
        # Regression (review C1): the query is untrusted input.  Prompt
        # rendering must treat it as a plain value, never as a template —
        # no KeyError/ValueError from str.format, and rerank() completes.
        llm = FakeLLMClient(responses=[_ranking((0, 0.9), (1, 0.8), (2, 0.7))])
        query = "What is {bad} {chunks} {query} {0:d} %(x)s $query"
        ranked = _reranker(llm).rerank(query, _results())
        assert [item.chunk_id for item in ranked] == ["c1", "c2", "c3"]
        (call,) = llm.calls
        prompt = call["messages"][0]["content"]
        # The query is inserted verbatim, not parsed as a template.
        assert (
            "User Query: What is {bad} {chunks} {query} {0:d} %(x)s $query"
            in prompt
        )

    def test_chunk_text_with_braces_does_not_raise(self):
        # Regression (review C1): chunk text is untrusted document
        # content (code, JSON, prose).  Braces in it must not be
        # interpreted as format fields.
        llm = FakeLLMClient(responses=[_ranking((0, 0.9), (1, 0.8), (2, 0.7))])
        results = [
            _search_result(
                "c1",
                text='def f():\n    return {"a": 1} and {unknown}',
                rrf_score=0.19,
            ),
            _search_result("c2", text="unbalanced { brace", rrf_score=0.14),
            _search_result(
                "c3", text="format field {0:s} and lone } brace", rrf_score=0.09
            ),
        ]
        ranked = _reranker(llm).rerank("Q?", results)
        assert [item.chunk_id for item in ranked] == ["c1", "c2", "c3"]
        (call,) = llm.calls
        prompt = call["messages"][0]["content"]
        # Each chunk's text is inserted verbatim.
        assert 'return {"a": 1} and {unknown}' in prompt
        assert "unbalanced { brace" in prompt
        assert "format field {0:s} and lone } brace" in prompt

    def test_called_as_single_user_message_with_configured_model(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.9))])
        _reranker(llm, model="chat-model").rerank("Q?", _results())
        (call,) = llm.calls
        assert call["messages"] == [
            {"role": "user", "content": call["messages"][0]["content"]}
        ]
        assert call["model"] == "chat-model"
        # Scoring should be deterministic.
        assert call["temperature"] == 0.0


# ---------------------------------------------------------------------------
# rerank() — happy path
# ---------------------------------------------------------------------------


class TestRerankHappyPath:
    def test_reorders_by_llm_relevance(self):
        llm = FakeLLMClient(responses=[_ranking((2, 0.9), (0, 0.7), (1, 0.5))])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c3", "c1", "c2"]
        assert [item.rerank_score for item in ranked] == [0.9, 0.7, 0.5]

    def test_rerank_score_does_not_clobber_rrf_or_raw_scores(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.9), (1, 0.8), (2, 0.7))])
        ranked = _reranker(llm).rerank("Q?", _results())
        first = ranked[0]
        assert first.rrf_score == 0.19
        assert first.chunk_text == "Paris is the capital of France."
        assert first.file_path == "doc.pdf"
        assert first.page_number == 1

    def test_input_results_are_not_mutated(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.9), (1, 0.8), (2, 0.7))])
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        # Originals keep their (None) rerank score and identity.
        assert all(item.rerank_score is None for item in results)
        # Returned items are annotated copies, not the same objects.
        assert all(
            ranked_item is not original
            for ranked_item, original in zip(ranked, results)
        )

    def test_ties_keep_llm_array_order(self):
        # c2 and c1 tie at 0.6; the LLM listed c2 first, so c2 stays
        # first.  c3 was not scored → 0.0, last.  (Zero threshold so
        # the unscored chunk is kept and its position is observable.)
        llm = FakeLLMClient(responses=[_ranking((1, 0.6), (0, 0.6))])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.0))
        ranked = reranker.rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c2", "c1", "c3"]
        assert [item.rerank_score for item in ranked] == [0.6, 0.6, 0.0]

    def test_empty_results_return_empty_without_llm_call(self):
        llm = FakeLLMClient()
        assert _reranker(llm).rerank("Q?", []) == []
        assert llm.calls == []


# ---------------------------------------------------------------------------
# rerank() — min_confidence filtering
# ---------------------------------------------------------------------------


class TestConfidenceFiltering:
    def test_chunks_below_min_confidence_are_dropped(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.9), (1, 0.4), (2, 0.7))])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.5))
        ranked = reranker.rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c1", "c3"]
        assert [item.rerank_score for item in ranked] == [0.9, 0.7]

    def test_chunk_at_threshold_is_kept(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.3), (1, 0.29))])
        ranked = _reranker(llm, config=SearchConfig(min_confidence=0.3)).rerank(
            "Q?", _results()
        )
        assert [item.chunk_id for item in ranked] == ["c1"]

    def test_all_below_threshold_returns_empty(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.2), (1, 0.1), (2, 0.0))])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.3))
        assert reranker.rerank("Q?", _results()) == []

    def test_zero_threshold_keeps_everything(self):
        llm = FakeLLMClient(responses=[_ranking((2, 0.9), (0, 0.0), (1, 0.0))])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.0))
        ranked = reranker.rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c3", "c1", "c2"]


# ---------------------------------------------------------------------------
# rerank() — JSON parsing robustness
# ---------------------------------------------------------------------------


class TestJsonParsing:
    def test_code_fenced_json_is_parsed(self):
        response = "```json\n" + _ranking((2, 0.9), (0, 0.8), (1, 0.4)) + "\n```"
        llm = FakeLLMClient(responses=[response])
        ranked = _reranker(llm).rerank("Q?", _results())
        # 0.4 is above the 0.3 threshold, so all three survive.
        assert [item.chunk_id for item in ranked] == ["c3", "c1", "c2"]

    def test_prose_around_the_array_is_tolerated(self):
        response = (
            "Here is my ranking of the chunks:\n"
            + _ranking((2, 0.9), (0, 0.8), (1, 0.4))
            + "\nHope this helps!"
        )
        llm = FakeLLMClient(responses=[response])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c3", "c1", "c2"]

    def test_chunk_not_scored_by_llm_is_treated_as_irrelevant(self):
        # Only c1 is scored; c2/c3 default to 0.0 and are filtered.
        llm = FakeLLMClient(responses=[_ranking((0, 0.9))])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c1"]
        assert ranked[0].rerank_score == 0.9

    def test_unscored_chunks_kept_last_with_zero_at_zero_threshold(self):
        llm = FakeLLMClient(responses=[_ranking((2, 0.9))])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.0))
        ranked = reranker.rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c3", "c1", "c2"]
        assert [item.rerank_score for item in ranked] == [0.9, 0.0, 0.0]

    def test_out_of_range_chunk_index_is_ignored(self):
        llm = FakeLLMClient(responses=[_ranking((0, 0.9), (7, 0.8), (-1, 0.7))])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c1"]

    def test_duplicate_chunk_index_first_occurrence_wins(self):
        llm = FakeLLMClient(
            responses=[_ranking((0, 0.1), (0, 0.9), (1, 0.8), (2, 0.7))]
        )
        # Zero threshold so c1 (scored 0.1 by the first, winning entry)
        # survives filtering and its score is observable.
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.0))
        ranked = reranker.rerank("Q?", _results())
        by_id = {item.chunk_id: item.rerank_score for item in ranked}
        assert by_id["c1"] == 0.1

    def test_relevance_is_clamped_to_unit_interval(self):
        llm = FakeLLMClient(responses=[_ranking((0, 1.5), (1, -0.4))])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.0))
        ranked = reranker.rerank("Q?", _results())
        by_id = {item.chunk_id: item.rerank_score for item in ranked}
        assert by_id["c1"] == 1.0
        assert by_id["c2"] == 0.0

    def test_numeric_string_values_are_accepted(self):
        response = json.dumps(
            [
                {"chunk_index": "2", "relevance": "0.9"},
                {"chunk_index": 0, "relevance": "0.8"},
                {"chunk_index": 1, "relevance": "0.4"},
            ]
        )
        llm = FakeLLMClient(responses=[response])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c3", "c1", "c2"]

    def test_non_numeric_relevance_entry_is_skipped(self):
        response = json.dumps(
            [
                {"chunk_index": 0, "relevance": "very relevant"},
                {"chunk_index": 1, "relevance": None},
                {"chunk_index": 2, "relevance": 0.9},
            ]
        )
        llm = FakeLLMClient(responses=[response])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c3"]

    def test_non_dict_entries_are_skipped(self):
        response = json.dumps(["not an object", {"chunk_index": 0, "relevance": 0.9}])
        llm = FakeLLMClient(responses=[response])
        ranked = _reranker(llm).rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c1"]

    def test_empty_json_array_scores_everything_zero(self):
        llm = FakeLLMClient(responses=["[]"])
        reranker = _reranker(llm, config=SearchConfig(min_confidence=0.0))
        ranked = reranker.rerank("Q?", _results())
        assert [item.chunk_id for item in ranked] == ["c1", "c2", "c3"]
        assert all(item.rerank_score == 0.0 for item in ranked)


# ---------------------------------------------------------------------------
# rerank() — fallback to RRF-only results
# ---------------------------------------------------------------------------


class TestFallback:
    def test_llm_error_returns_original_results_unchanged(self):
        llm = FakeLLMClient(error=openai.OpenAIError("connection refused"))
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert ranked == results
        assert all(item is original for item, original in zip(ranked, results))
        assert all(item.rerank_score is None for item in ranked)

    def test_api_connection_error_falls_back(self):
        request = SimpleNamespace(headers={})
        llm = FakeLLMClient(error=openai.APIConnectionError(request=request))
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert [item.chunk_id for item in ranked] == ["c1", "c2", "c3"]

    def test_no_choices_falls_back(self):
        llm = FakeLLMClient()

        def _no_choices(**kwargs) -> SimpleNamespace:
            llm.calls.append(kwargs)
            return SimpleNamespace(choices=[])

        llm.chat.completions.create = _no_choices  # type: ignore[method-assign]
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert ranked == results

    def test_empty_completion_falls_back(self):
        llm = FakeLLMClient(responses=[""])
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert ranked == results
        assert all(item.rerank_score is None for item in ranked)

    def test_unparseable_response_falls_back(self):
        llm = FakeLLMClient(responses=["I cannot rank these chunks."])
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert ranked == results

    def test_json_object_instead_of_array_falls_back(self):
        llm = FakeLLMClient(responses=['{"chunk_index": 0, "relevance": 0.9}'])
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert ranked == results

    def test_malformed_json_falls_back(self):
        llm = FakeLLMClient(responses=['[{"chunk_index": 0,'])
        results = _results()
        ranked = _reranker(llm).rerank("Q?", results)
        assert ranked == results


# ---------------------------------------------------------------------------
# Integration with AnswerAgent (Reranker protocol)
# ---------------------------------------------------------------------------


class FakeEmbedder:
    """Scripted stand-in for :class:`Embedder` (no network calls)."""

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(
            dense_vectors=[[0.1, 0.2] for _ in texts],
            sparse_vectors=[{} for _ in texts],
        )


class StubStore:
    """Scripted stand-in for :class:`QdrantStore` (mocks Qdrant)."""

    def __init__(
        self,
        dense_hits: Sequence[object] = (),
        sparse_hits: Sequence[object] = (),
    ) -> None:
        self.dense_hits = list(dense_hits)
        self.sparse_hits = list(sparse_hits)

    def query_dense(self, vector, limit: int = 10):
        return SimpleNamespace(points=list(self.dense_hits))

    def query_sparse(self, vector, limit: int = 10):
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
        id=chunk_id,
        score=score,
        payload={"text": text, "file_path": file_path, "page_number": page_number},
    )


def _agent_config() -> RetrievalConfig:
    return RetrievalConfig(
        llm=LLMConfig(
            api_url="http://fake-llm:9931/v1",
            model="test-chat-model",
            max_tokens=128,
            temperature=0.1,
        ),
        search=SearchConfig(
            top_k_dense=10, top_k_sparse=10, final_k=5, min_confidence=0.3
        ),
        context=ContextConfig(
            max_history_turns=100, compaction_threshold=0.5, compaction_keep_recent=2
        ),
    )


def _agent_hits() -> list[SimpleNamespace]:
    return [
        _hit(
            "c1",
            0.9,
            text="Paris is the capital of France.",
            file_path="geo.pdf",
            page_number=3,
        ),
        _hit(
            "c2", 0.8, text="France borders Spain.", file_path="geo.pdf", page_number=4
        ),
        _hit(
            "c3",
            0.6,
            text="Berlin is the capital of Germany.",
            file_path="history.pdf",
            page_number=12,
        ),
    ]


def _agent_with_llm_reranker(
    llm: FakeLLMClient,
    reranker_llm: FakeLLMClient | None = None,
) -> tuple[AnswerAgent, FakeLLMClient, FakeLLMClient]:
    """Build an agent whose reranker is a real LLMReranker on a fake client."""
    reranker_llm = reranker_llm or FakeLLMClient()
    reranker = LLMReranker(reranker_llm, "test-rerank-model", _agent_config().search)
    agent = AnswerAgent(
        store=StubStore(dense_hits=_agent_hits()),
        config=_agent_config(),
        embedder=FakeEmbedder(),
        llm_client=llm,
        reranker=reranker,
    )
    return agent, llm, reranker_llm


class TestAgentIntegration:
    def test_llm_reranker_reorders_results_flowing_into_the_answer(self):
        # The reranker promotes c3 (Berlin) to the top; the answer LLM
        # is a separate client.  First queued response → rerank call,
        # second → answer generation.
        answer_llm = FakeLLMClient(responses=["The answer."])
        reranker_llm = FakeLLMClient(responses=[_ranking((2, 0.9), (0, 0.7), (1, 0.5))])
        agent, answer_llm, reranker_llm = _agent_with_llm_reranker(
            answer_llm, reranker_llm
        )
        response = agent.answer("What is the capital of France?")

        assert response.answer == "The answer."
        # Reordering flowed through to the prompt and the response.
        prompt = answer_llm.calls[0]["messages"][0]["content"]
        assert prompt.index("Berlin is the capital of Germany.") < prompt.index(
            "Paris is the capital of France."
        )
        assert [item.chunk_id for item in response.search_results.items] == [
            "c3",
            "c1",
            "c2",
        ]
        # Each result carries the LLM-assigned relevance.
        assert [item.rerank_score for item in response.search_results.items] == [
            0.9,
            0.7,
            0.5,
        ]
        assert reranker_llm.calls and answer_llm.calls

    def test_reranker_filtering_all_results_yields_no_info_response(self):
        answer_llm = FakeLLMClient(responses=["The answer."])
        reranker_llm = FakeLLMClient(responses=[_ranking((0, 0.1), (1, 0.1), (2, 0.1))])
        agent, answer_llm, _ = _agent_with_llm_reranker(answer_llm, reranker_llm)
        response = agent.answer("What is the capital of France?")
        # Everything fell below min_confidence → no-info fallback, and
        # the answer LLM was never called.
        assert response.answer == NO_INFO_MESSAGE
        assert answer_llm.calls == []
        assert agent.conversation.get_turn_count() == 0

    def test_reranker_llm_failure_falls_back_to_rrf_order(self):
        answer_llm = FakeLLMClient(responses=["The answer."])
        reranker_llm = FakeLLMClient(error=openai.OpenAIError("reranker down"))
        agent, answer_llm, _ = _agent_with_llm_reranker(answer_llm, reranker_llm)
        response = agent.answer("What is the capital of France?")
        # The reranker failure degrades to RRF order; the answer is
        # still generated.
        assert response.answer == "The answer."
        assert [item.chunk_id for item in response.search_results.items] == [
            "c1",
            "c2",
            "c3",
        ]
        assert all(item.rerank_score is None for item in response.search_results.items)


# ---------------------------------------------------------------------------
# SearchResult model addition & package exports
# ---------------------------------------------------------------------------


class TestSearchResultModel:
    def test_rerank_score_defaults_to_none(self):
        assert _search_result().rerank_score is None

    def test_rerank_score_can_be_set(self):
        assert _search_result(rerank_score=0.85).rerank_score == 0.85


class TestPackageExports:
    def test_search_package_reexports_llm_reranker(self):
        import rag_system.retrieve.search as search_pkg

        assert search_pkg.LLMReranker is LLMReranker

    def test_retrieve_package_reexports_llm_reranker(self):
        import rag_system.retrieve as retrieve_pkg

        assert retrieve_pkg.LLMReranker is LLMReranker
