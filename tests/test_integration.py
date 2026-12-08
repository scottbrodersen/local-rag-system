"""End-to-end integration tests (plan task 5.3).

Ingests the sample PDF fixture through the *real* pipeline (PDF →
chunks → embeddings → Qdrant), then queries it through the *real*
retrieval stack (hybrid search → prompt → local LLM):

1. end-to-end: ingest a PDF, then query it via the agent;
2. a follow-up question that references the previous exchange;
3. context compaction with a simulated long conversation.

Fixture: ``tests/fixtures/sample.pdf`` — "The Plan for a Stronger
Canada: National Security" (10 pages).  Section → page map used by the
assertions: Foreign Policy = page 6, Defence = page 7.

**Requires the local LLM server** (``make server``): both the
embedding and chat endpoints must be reachable at ``localhost:9931``.
If the server is not running, the whole module is skipped so the
default suite stays green.  Run just this module with::

    make server            # terminal 1
    pytest tests/test_integration.py -v   # terminal 2
"""

from __future__ import annotations

from pathlib import Path

import pytest
from openai import OpenAI

from rag_system.config import (
    Config,
    ContextConfig,
    LLMConfig,
    RetrievalConfig,
    SearchConfig,
)
from rag_system.ingest.embedding.embedder import Embedder
from rag_system.ingest.pipeline import run_pipeline
from rag_system.ingest.storage.qdrant_store import QdrantStore
from rag_system.retrieve.agent.answer_generator import (
    LLM_UNAVAILABLE_MESSAGE,
    NO_INFO_MESSAGE,
    AnswerAgent,
)

FIXTURE_PDF = Path(__file__).resolve().parent / "fixtures" / "sample.pdf"

#: Must match the model aliases in models.ini / config.yaml.
API_URL = "http://localhost:9931/v1"
EMBED_MODEL = "embed-model"
CHAT_MODEL = "chat-model"

#: Fixed fallback answers the agent returns instead of a real answer.
FALLBACKS = {NO_INFO_MESSAGE, LLM_UNAVAILABLE_MESSAGE}

#: ~450 chars of realistic document content, repeated to size the
#: simulated conversation turns for the compaction test.
FILLER_PARAGRAPH = (
    "Canada's national security strategy rests on a set of mutually "
    "reinforcing capabilities. A disciplined approach gives the country "
    "more freedom to act, raises the cost of acting against it, and keeps "
    "the world open, peaceful and predictable for Canadians and Canadian "
    "businesses. The government will work with domestic partners, "
    "including all levels of government, Indigenous Peoples and Northern "
    "communities, to strengthen defences and build resilience against "
    "the threats facing Canadians."
)


def _server_available() -> bool:
    """Probe the local LLM server: both model aliases must be served."""
    try:
        client = OpenAI(api_key="not-needed", base_url=API_URL, timeout=5.0)
        names = {m.id for m in client.models.list().data}
        return EMBED_MODEL in names and CHAT_MODEL in names
    except Exception:  # noqa: BLE001 - availability probe: any failure means "server not ready"
        return False


# ------------------------------------------------------------------
# Fixtures
# ------------------------------------------------------------------


@pytest.fixture(scope="session", autouse=True)
def require_server():
    """Skip the whole module unless the local LLM server is running."""
    if not _server_available():
        pytest.skip(
            f"LLM server not reachable at {API_URL} (models "
            f"{EMBED_MODEL!r}, {CHAT_MODEL!r}) — start it with 'make server'"
        )


@pytest.fixture(scope="session")
def ingest_config(tmp_path_factory) -> Config:
    """Self-contained config: fixture PDF, temp Qdrant dir, local server.

    Deliberately does NOT read config.yaml — the test pins every
    parameter so results are reproducible regardless of local edits.
    """
    storage = tmp_path_factory.mktemp("qdrant_integration")
    return Config.model_validate(
        {
            "documents": [str(FIXTURE_PDF)],
            "chunking": {
                "strategy": "heading_aware",
                "chunk_size": 500,
                "overlap": 50,
                "max_chunk_size": 1000,
                "heading_size_ratio": 1.2,
            },
            "embedding": {
                "api_url": API_URL,
                "model": EMBED_MODEL,
                "batch_size": 32,
                "sparse": True,
            },
            "qdrant": {
                "storage_path": str(storage),
                "collection_name": "integration_chunks",
                "vector_size": 768,
                "distance": "Cosine",
            },
            "retrieve": {
                "llm": {
                    "api_url": API_URL,
                    "model": CHAT_MODEL,
                    "max_tokens": 8192,
                    "temperature": 0.1,
                },
                "search": {
                    "top_k_dense": 10,
                    "top_k_sparse": 10,
                    "final_k": 5,
                    "rrf_k": 10,
                    "rerank": False,
                    "min_confidence": 0.3,
                },
                "context": {
                    "max_context_tokens": 65536,
                    "max_history_turns": 20,
                    "compaction_threshold": 0.8,
                    "compaction_keep_recent": 5,
                },
            },
        }
    )


@pytest.fixture(scope="session")
def ingest_summary(ingest_config: Config) -> dict:
    """Run the real pipeline once per session (embedding 40 chunks)."""
    return run_pipeline(ingest_config)


@pytest.fixture(scope="session")
def store(ingest_summary: dict, ingest_config: Config):
    """Qdrant store over the ingested data (opened after the pipeline)."""
    q = ingest_config.qdrant
    s = QdrantStore(
        storage_path=q.storage_path,
        collection_name=q.collection_name,
        vector_size=q.vector_size,
        distance=q.distance,
        timeout=q.timeout,
        sparse=ingest_config.embedding.sparse,
    )
    s.create_or_load_collection()
    yield s
    s.close()


@pytest.fixture(scope="session")
def embedder(ingest_config: Config) -> Embedder:
    e = ingest_config.embedding
    return Embedder(
        api_url=e.api_url,
        model=e.model,
        batch_size=e.batch_size,
        rate_limit_delay=e.rate_limit_delay,
        max_tokens_per_minute=e.max_tokens_per_minute,
    )


@pytest.fixture(scope="session")
def agent(store, ingest_config: Config, embedder: Embedder) -> AnswerAgent:
    """The real agent: hybrid search + local LLM + conversation memory."""
    return AnswerAgent(store=store, config=ingest_config.retrieve, embedder=embedder)


@pytest.fixture()
def followup_agent(store, ingest_config: Config, embedder: Embedder) -> AnswerAgent:
    """Fresh agent (fresh conversation) so the follow-up test is
    self-contained and order-independent."""
    return AnswerAgent(store=store, config=ingest_config.retrieve, embedder=embedder)


@pytest.fixture()
def compacting_agent(store, embedder: Embedder) -> AnswerAgent:
    """Agent with a small context window so compaction triggers quickly.

    Budget: 0.8 × 1500 = 1200 estimated tokens; the simulated
    conversation below exceeds it.  The compaction summarizer is the
    real chat model (wired automatically by the agent).
    """
    config = RetrievalConfig(
        llm=LLMConfig(api_url=API_URL, model=CHAT_MODEL, max_tokens=8192, temperature=0.1),
        search=SearchConfig(),
        context=ContextConfig(
            max_context_tokens=1500,
            max_history_turns=20,
            compaction_threshold=0.8,
            compaction_keep_recent=2,
        ),
    )
    return AnswerAgent(store=store, config=config, embedder=embedder)


# ------------------------------------------------------------------
# 1. Ingest
# ------------------------------------------------------------------


class TestIngest:
    def test_pipeline_summary(self, ingest_summary: dict):
        s = ingest_summary
        assert s["documents_processed"] == 1
        assert s["total_pages"] == 10
        assert s["errors"] == []
        # Deterministic for the fixture + the pinned chunking config.
        assert s["total_chunks"] == 40
        assert s["vectors_stored"] == s["total_chunks"]

    def test_store_holds_all_chunks(self, store, ingest_summary: dict):
        assert store.count() == ingest_summary["vectors_stored"]


# ------------------------------------------------------------------
# 2. End-to-end query via the agent
# ------------------------------------------------------------------


class TestEndToEnd:
    def test_question_answered_from_correct_section(self, agent: AnswerAgent):
        response = agent.answer("What is the primary goal of Canada's foreign policy?")

        assert not response.degraded
        assert response.answer not in FALLBACKS
        assert len(response.answer) > 50
        assert response.sources, "answer must cite sources"
        assert all(src["file_path"] == str(FIXTURE_PDF) for src in response.sources)

        # "primary goal" occurs only in the Foreign Policy section (page 6).
        pages = {src["page_number"] for src in response.sources}
        assert 6 in pages, (
            f"expected the Foreign Policy section (page 6) among sources, "
            f"got pages {sorted(pages)}"
        )
        # The section's key phrase must appear in the grounded answer.
        assert "strategic autonomy" in response.answer.lower()

        assert agent.conversation.get_turn_count() == 2


# ------------------------------------------------------------------
# 3. Follow-up question referencing the previous exchange
# ------------------------------------------------------------------


class TestFollowUp:
    def test_follow_up_uses_conversation_context(self, followup_agent: AnswerAgent):
        agent = followup_agent
        first = agent.answer("What is the primary goal of Canada's foreign policy?")
        assert first.answer not in FALLBACKS

        # The follow-up references the previous answer ("that goal") —
        # the agent must interpret it via the conversation context and
        # ground the new answer in the Defence section (page 7).
        followup = agent.answer("How does the plan address that goal in the area of defence?")

        assert not followup.degraded
        assert followup.answer not in FALLBACKS
        pages = {src["page_number"] for src in followup.sources}
        assert 7 in pages, (
            f"expected the Defence section (page 7) among sources, "
            f"got pages {sorted(pages)}"
        )
        answer = followup.answer.lower()
        assert "defence" in answer or "armed forces" in answer

        # Two Q&A pairs recorded in conversation memory.
        assert agent.conversation.get_turn_count() == 4


# ------------------------------------------------------------------
# 4. Context compaction with a simulated long conversation
# ------------------------------------------------------------------


class TestCompaction:
    def test_long_conversation_is_compacted(self, compacting_agent: AnswerAgent):
        agent = compacting_agent

        # Simulate a long conversation: 6 Q&A pairs (~1.5k estimated
        # tokens) against a 1.2k budget (0.8 × 1500).  12 turns stays
        # under the 20-turn cap, so only compaction can shrink history.
        topics = [
            "foreign policy",
            "defence spending",
            "public safety",
            "intelligence partnerships",
            "economic security",
            "implementation",
        ]
        for topic in topics:
            agent.conversation.add_turn("user", f"What does the plan say about {topic}?")
            agent.conversation.add_turn(
                "assistant", f"The plan addresses {topic}: " + FILLER_PARAGRAPH * 2
            )
        turns_before = agent.conversation.get_turn_count()
        assert turns_before == 12

        # This answer() call triggers get_context() → compaction (a real
        # LLM summarization of the older turns) → the answer itself.
        #
        # The question is deliberately document-grounded (not a meta
        # question about the conversation): the chat model is a
        # reasoning model configured with high reasoning effort, and
        # open-ended prompts can make it spend its whole output budget
        # on thinking, leaving the content stream empty.  A grounded
        # question matches the system prompt's grounding instruction and
        # answers reliably.  As a belt-and-braces measure the call is
        # retried once when the model still returns an empty completion
        # or the summarizer fails (both degrade safely: no turn is
        # recorded for a fallback answer, so the retry starts clean).
        response = None
        for _ in range(2):
            response = agent.answer("What does the plan say about implementation?")
            compacted = agent.conversation.get_turn_count() < turns_before
            if response.answer not in FALLBACKS and compacted:
                break

        assert response.answer not in FALLBACKS
        assert len(response.answer) > 50

        # Grounded in the Implementation section (page 10).
        pages = {src["page_number"] for src in response.sources}
        assert 10 in pages, (
            f"expected the Implementation section (page 10) among sources, "
            f"got pages {sorted(pages)}"
        )

        turns_after = agent.conversation.get_turn_count()
        assert turns_after < turns_before, (
            f"compaction should fold older turns into a summary "
            f"(still {turns_after} turns)"
        )
