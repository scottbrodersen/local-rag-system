"""Tests for :class:`HybridSearcher` and the search data models.

Unit tests mock Qdrant and the embedder entirely (no network, no
disk); the final integration class runs against a real in-process
Qdrant instance with a scripted embedder.
"""

from __future__ import annotations

from collections.abc import Sequence
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest

from rag_system.config import SearchConfig
from rag_system.ingest.chunking.models import Chunk
from rag_system.ingest.embedding.embedder import Embedder, EmbeddingResult
from rag_system.ingest.storage.qdrant_store import QdrantStore
from rag_system.ingest.storage.sparse_ids import token_to_index
from rag_system.retrieve.search.errors import EmbeddingError, VectorStoreError
from rag_system.retrieve.search.hybrid_search import HybridSearcher
from rag_system.retrieve.search.models import SearchResult, SearchResults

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
    """Embedder that always raises, simulating a dead embedding server.

    Mirrors the real :class:`Embedder`, which wraps exhausted openai
    API/connection errors in a ``RuntimeError`` (it never lets the raw
    openai or socket errors escape ``embed_texts``).
    """

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        raise RuntimeError("embedding server unavailable")


class NoDenseEmbedder:
    """Embedder whose dense slot is ``None`` (skipped-text case)."""

    def embed_texts(self, texts: list[str]) -> EmbeddingResult:
        return EmbeddingResult(dense_vectors=[None], sparse_vectors=[{}])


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
        self.dense_vectors: list[list[float]] = []
        self.dense_limits: list[int] = []
        self.sparse_vectors: list = []
        self.sparse_limits: list[int] = []

    def query_dense(self, vector: Sequence[float], limit: int = 10):
        self.dense_vectors.append(list(vector))
        self.dense_limits.append(limit)
        if self.dense_error is not None:
            raise self.dense_error
        return SimpleNamespace(points=list(self.dense_hits))

    def query_sparse(self, vector, limit: int = 10):
        self.sparse_vectors.append(vector)
        self.sparse_limits.append(limit)
        if self.sparse_error is not None:
            raise self.sparse_error
        return SimpleNamespace(points=list(self.sparse_hits))


_UNSET = object()


def _hit(
    chunk_id: str,
    score: float,
    text: str = "chunk text",
    file_path: str = "doc.pdf",
    page_number: int = 1,
    payload: dict | None = _UNSET,
) -> SimpleNamespace:
    """Build a stand-in for a Qdrant ``ScoredPoint``."""
    if payload is _UNSET:
        payload = {"text": text, "file_path": file_path, "page_number": page_number}
    return SimpleNamespace(id=chunk_id, score=score, payload=payload)


def _config(**overrides) -> SearchConfig:
    kwargs = {"top_k_dense": 10, "top_k_sparse": 10, "final_k": 5}
    kwargs.update(overrides)
    return SearchConfig(**kwargs)


def _searcher(
    store: StubStore,
    embedder: FakeEmbedder | None = None,
    config: SearchConfig | None = None,
) -> HybridSearcher:
    return HybridSearcher(
        store=store,
        config=config or _config(),
        embedder=embedder or FakeEmbedder(dense=[0.1, 0.2], sparse={"query": 1.0}),
    )


# ---------------------------------------------------------------------------
# SearchResults / SearchResult models
# ---------------------------------------------------------------------------


class TestSearchResultsModel:
    def test_default_items_are_empty(self):
        results = SearchResults()
        assert results.items == []
        assert results.query == ""
        assert results.count == 0
        assert results.is_empty

    def test_count_and_is_empty(self):
        item = SearchResult(
            chunk_id="a",
            chunk_text="t",
            file_path="f",
            page_number=1,
            rrf_score=1.0,
        )
        results = SearchResults(items=[item], query="q")
        assert results.count == 1
        assert not results.is_empty


class TestSearchResultModel:
    def test_scores_default_to_none(self):
        item = SearchResult(
            chunk_id="a",
            chunk_text="t",
            file_path="f",
            page_number=1,
            rrf_score=0.5,
        )
        assert item.dense_score is None
        assert item.sparse_score is None


# ---------------------------------------------------------------------------
# HybridSearcher — search behaviour
# ---------------------------------------------------------------------------


class TestSearchBasics:
    def test_returns_search_results(self):
        store = StubStore(dense_hits=[_hit("a", 0.9)])
        results = _searcher(store).search("what is this")
        assert isinstance(results, SearchResults)
        assert results.count == 1
        assert not results.is_empty

    def test_original_query_is_preserved(self):
        store = StubStore(dense_hits=[_hit("a", 0.9)])
        results = _searcher(store).search("  what is this  ")
        assert results.query == "  what is this  "

    def test_empty_query_returns_no_results(self):
        embedder = FakeEmbedder()
        store = StubStore()
        assert _searcher(store, embedder).search("").is_empty

    def test_whitespace_query_returns_no_results(self):
        embedder = FakeEmbedder()
        store = StubStore()
        assert _searcher(store, embedder).search("   ").is_empty

    def test_empty_query_does_not_embed(self):
        embedder = FakeEmbedder()
        _searcher(StubStore(), embedder).search("")
        assert embedder.calls == []

    def test_query_is_stripped_before_embedding(self):
        embedder = FakeEmbedder()
        _searcher(StubStore(), embedder).search("  hello there  ")
        assert embedder.calls == [["hello there"]]

    def test_limit_and_vector_passed_to_store(self):
        embedder = FakeEmbedder(dense=[0.3, 0.4], sparse={"hello": 1.0})
        store = StubStore(dense_hits=[_hit("a", 0.9)], sparse_hits=[_hit("a", 0.8)])
        _searcher(store, embedder, _config(top_k_dense=7, top_k_sparse=3)).search("q")
        assert store.dense_vectors == [[0.3, 0.4]]
        assert store.dense_limits == [7]
        assert store.sparse_limits == [3]


# ---------------------------------------------------------------------------
# HybridSearcher — RRF ranking
# ---------------------------------------------------------------------------


class TestRrfRanking:
    def test_dense_only_hits(self):
        store = StubStore(dense_hits=[_hit("a", 0.9), _hit("b", 0.8)])
        results = _searcher(store, FakeEmbedder(sparse=None)).search("q")
        assert [r.chunk_id for r in results.items] == ["a", "b"]
        assert all(r.sparse_score is None for r in results.items)

    def test_sparse_only_hits(self):
        store = StubStore(sparse_hits=[_hit("a", 0.7)])
        results = _searcher(store, FakeEmbedder(sparse={"a": 1.0})).search("q")
        assert [r.chunk_id for r in results.items] == ["a"]
        assert results.items[0].dense_score is None

    def test_rrf_scores_and_order(self):
        """Chunk in both legs gets the sum of both RRF terms."""
        store = StubStore(
            dense_hits=[_hit("a", 0.9), _hit("b", 0.8)],
            sparse_hits=[_hit("a", 0.7), _hit("c", 0.6)],
        )
        results = _searcher(store).search("q")

        # a: rank 1 in both → 2/(rrf_k+1); c: rank 2 in sparse → 1/(rrf_k+2);
        # b: rank 2 in dense → 1/(rrf_k+2). c and b tie → chunk-id tiebreak.
        assert [r.chunk_id for r in results.items] == ["a", "b", "c"]

        rrf_k = _config().rrf_k
        by_id = {r.chunk_id: r for r in results.items}
        assert by_id["a"].rrf_score == pytest.approx(2.0 / (rrf_k + 1))
        assert by_id["b"].rrf_score == pytest.approx(1.0 / (rrf_k + 2))
        assert by_id["c"].rrf_score == pytest.approx(1.0 / (rrf_k + 2))

    def test_raw_scores_recorded_per_leg(self):
        store = StubStore(
            dense_hits=[_hit("a", 0.9), _hit("b", 0.8)],
            sparse_hits=[_hit("a", 0.7), _hit("c", 0.6)],
        )
        by_id = {r.chunk_id: r for r in _searcher(store).search("q").items}
        assert by_id["a"].dense_score == pytest.approx(0.9)
        assert by_id["a"].sparse_score == pytest.approx(0.7)
        assert by_id["b"].sparse_score is None
        assert by_id["c"].dense_score is None

    def test_final_k_limits_results(self):
        hits = [_hit(f"c{i}", 1.0 - i * 0.1) for i in range(5)]
        store = StubStore(dense_hits=hits)
        results = _searcher(store, FakeEmbedder(sparse=None), _config(final_k=2)).search("q")
        assert [r.chunk_id for r in results.items] == ["c0", "c1"]

    def test_final_k_larger_than_hits(self):
        store = StubStore(dense_hits=[_hit("a", 0.9)])
        results = _searcher(store, FakeEmbedder(sparse=None), _config(final_k=5)).search("q")
        assert results.count == 1

    def test_no_hits_returns_empty(self):
        store = StubStore()
        results = _searcher(store, FakeEmbedder(sparse=None)).search("q")
        assert results.is_empty


# ---------------------------------------------------------------------------
# HybridSearcher — payload mapping
# ---------------------------------------------------------------------------


class TestPayloadMapping:
    def test_maps_payload_fields(self):
        store = StubStore(
            dense_hits=[_hit("a", 0.9, text="full text", file_path="a/b.pdf", page_number=3)]
        )
        item = _searcher(store, FakeEmbedder(sparse=None)).search("q").items[0]
        assert item.chunk_id == "a"
        assert item.chunk_text == "full text"
        assert item.file_path == "a/b.pdf"
        assert item.page_number == 3

    def test_missing_payload_defaults(self):
        store = StubStore(dense_hits=[_hit("a", 0.9, payload=None)])
        item = _searcher(store, FakeEmbedder(sparse=None)).search("q").items[0]
        assert item.chunk_text == ""
        assert item.file_path == ""
        assert item.page_number == 0

    def test_missing_payload_keys_default(self):
        store = StubStore(dense_hits=[_hit("a", 0.9, payload={})])
        item = _searcher(store, FakeEmbedder(sparse=None)).search("q").items[0]
        assert item.chunk_text == ""
        assert item.file_path == ""
        assert item.page_number == 0


# ---------------------------------------------------------------------------
# HybridSearcher — failure handling (embedding and store legs raise)
# ---------------------------------------------------------------------------


class TestFailureHandling:
    def test_embedding_failure_raises(self):
        with pytest.raises(EmbeddingError) as excinfo:
            _searcher(StubStore(), FailingEmbedder()).search("q")
        assert excinfo.value.query == "q"
        assert isinstance(excinfo.value.cause, RuntimeError)

    def test_missing_dense_vector_raises(self):
        store = StubStore()
        with pytest.raises(EmbeddingError) as excinfo:
            _searcher(store, NoDenseEmbedder()).search("q")
        assert excinfo.value.query == "q"
        assert excinfo.value.cause is None
        # The dense leg is never reached when embedding yields no vector.
        assert store.dense_vectors == []

    def test_dense_store_failure_raises(self):
        store = StubStore(dense_error=RuntimeError("qdrant down"))
        with pytest.raises(VectorStoreError) as excinfo:
            _searcher(store).search("q")
        assert excinfo.value.leg == "dense"
        assert isinstance(excinfo.value.cause, RuntimeError)

    def test_sparse_store_failure_raises(self):
        # Dense succeeds; a non-empty sparse query is required so the sparse
        # leg is actually issued, and its failure aborts the search.
        store = StubStore(
            dense_hits=[_hit("d", 0.5)],
            sparse_error=RuntimeError("no sparse space"),
        )
        with pytest.raises(VectorStoreError) as excinfo:
            _searcher(store, FakeEmbedder(sparse={"a": 1.0})).search("q")
        assert excinfo.value.leg == "sparse"
        assert isinstance(excinfo.value.cause, RuntimeError)

    def test_both_stores_unavailable_raises(self):
        # The dense leg runs first, so its failure is the one surfaced.
        store = StubStore(
            dense_error=RuntimeError("a"),
            sparse_error=RuntimeError("b"),
        )
        with pytest.raises(VectorStoreError) as excinfo:
            _searcher(store, FakeEmbedder(sparse={"a": 1.0})).search("q")
        assert excinfo.value.leg == "dense"

    def test_empty_sparse_vector_is_not_an_error(self):
        # A query with no keyword tokens skips the sparse leg gracefully
        # (no sparse hits) rather than raising.
        store = StubStore(dense_hits=[_hit("d", 0.5)])
        results = _searcher(store, FakeEmbedder(sparse=None)).search("q")
        assert [r.chunk_id for r in results.items] == ["d"]
        assert results.items[0].sparse_score is None


# ---------------------------------------------------------------------------
# HybridSearcher — sparse query construction
# ---------------------------------------------------------------------------


class TestSparseQueryConstruction:
    def test_empty_sparse_dict_skips_sparse_query(self):
        store = StubStore(dense_hits=[_hit("a", 0.9)])
        _searcher(store, FakeEmbedder(sparse={})).search("q")
        assert store.sparse_vectors == []

    def test_sparse_query_uses_stable_token_mapping(self):
        embedder = FakeEmbedder(sparse={"alpha": 1.0, "beta": 0.5})
        store = StubStore(dense_hits=[_hit("a", 0.9)])
        _searcher(store, embedder).search("q")

        assert len(store.sparse_vectors) == 1
        query_vector = store.sparse_vectors[0]
        expected_pairs = sorted(
            [(token_to_index("alpha"), 1.0), (token_to_index("beta"), 0.5)],
            key=lambda pair: pair[0],
        )
        expected_indices = [index for index, _ in expected_pairs]
        expected_values = [value for _, value in expected_pairs]
        assert query_vector.indices == expected_indices
        assert query_vector.values == expected_values


# ---------------------------------------------------------------------------
# HybridSearcher — SearchConfig validation
# ---------------------------------------------------------------------------


class TestSearchConfigValidation:
    def test_defaults(self):
        config = SearchConfig()
        assert config.top_k_dense == 10
        assert config.top_k_sparse == 10
        assert config.final_k == 5
        assert config.rrf_k == 10
        assert config.min_confidence == 0.3

    @pytest.mark.parametrize(
        "field", ["top_k_dense", "top_k_sparse", "final_k", "rrf_k"]
    )
    def test_count_must_be_positive(self, field):
        with pytest.raises(ValueError):
            _config(**{field: 0})

    def test_min_confidence_must_be_in_range(self):
        with pytest.raises(ValueError):
            _config(min_confidence=-0.1)
        with pytest.raises(ValueError):
            _config(min_confidence=1.1)


# ---------------------------------------------------------------------------
# Integration — real in-process Qdrant, scripted embedder (no network)
# ---------------------------------------------------------------------------


class TestIntegrationWithQdrant:
    """End-to-end hybrid search against a real local Qdrant store."""

    @pytest.fixture
    def store(self, tmp_path) -> QdrantStore:
        store = QdrantStore(
            storage_path=str(tmp_path / "qdrant_data"),
            collection_name="test_rag_chunks",
            vector_size=4,
            distance="Cosine",
        )
        store.create_or_load_collection()
        yield store
        store.close()

    @staticmethod
    def _chunks() -> list[Chunk]:
        """Three orthogonal chunks: each matches a different query axis.

        Qdrant point ids must be UUIDs in local mode, so chunk ids are
        derived deterministically via ``uuid5`` (project convention).
        """

        def sparse(text: str) -> dict[str, float]:
            return {token: 1.0 for token in Embedder.tokenize(text)}

        def chunk_id(file_path: str, page: int, index: int) -> str:
            return str(uuid5(NAMESPACE_URL, f"{file_path}/{page}/{index}"))

        return [
            Chunk(
                id=chunk_id("alpha.pdf", 1, 0),
                text="Alpha is the first Greek letter.",
                file_path="alpha.pdf",
                page_number=1,
                chunk_index=0,
                dense_vector=[1.0, 0.0, 0.0, 0.0],
                sparse_vector=sparse("alpha first greek letter"),
            ),
            Chunk(
                id=chunk_id("beta.pdf", 2, 1),
                text="Beta is the second Greek letter.",
                file_path="beta.pdf",
                page_number=2,
                chunk_index=1,
                dense_vector=[0.0, 1.0, 0.0, 0.0],
                sparse_vector=sparse("beta second greek letter"),
            ),
            Chunk(
                id=chunk_id("gamma.pdf", 3, 2),
                text="Gamma is the third Greek letter.",
                file_path="gamma.pdf",
                page_number=3,
                chunk_index=2,
                dense_vector=[0.0, 0.0, 1.0, 0.0],
                sparse_vector=sparse("gamma third greek letter"),
            ),
        ]

    def test_search_flow(self, store: QdrantStore) -> None:
        """Query 'alpha' → the alpha chunk wins on both legs."""
        chunks = self._chunks()
        result = store.upsert_chunks(chunks)
        assert result.upserted == 3

        embedder = FakeEmbedder(
            dense=[1.0, 0.0, 0.0, 0.0],
            sparse={token: 1.0 for token in Embedder.tokenize("alpha")},
        )
        searcher = HybridSearcher(
            store=store,
            config=_config(final_k=5),
            embedder=embedder,
        )
        results = searcher.search("alpha")

        assert results.count == 3
        assert results.items[0].chunk_id == chunks[0].id
        assert results.items[0].file_path == "alpha.pdf"
        assert results.items[0].page_number == 1
        assert results.items[0].chunk_text == "Alpha is the first Greek letter."
        assert results.items[0].dense_score is not None
        assert results.items[0].sparse_score is not None
        assert results.items[0].rrf_score > results.items[1].rrf_score

    def test_store_unavailable_raises(self, tmp_path) -> None:
        """A store whose collection was never created raises VectorStoreError."""
        store = QdrantStore(
            storage_path=str(tmp_path / "qdrant_data"),
            collection_name="missing_collection",
            vector_size=4,
            distance="Cosine",
        )
        embedder = FakeEmbedder(dense=[1.0, 0.0, 0.0, 0.0], sparse={})
        searcher = HybridSearcher(
            store=store, config=_config(), embedder=embedder
        )
        with pytest.raises(VectorStoreError) as excinfo:
            searcher.search("anything")
        assert excinfo.value.leg == "dense"
        store.close()
