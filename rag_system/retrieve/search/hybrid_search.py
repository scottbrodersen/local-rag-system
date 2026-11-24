"""Hybrid (dense + sparse) search over the Qdrant chunk collection.

Two search legs run against Qdrant — dense (semantic) and sparse
(keyword) — and their ranked lists are merged with Reciprocal Rank
Fusion (RRF).  RRF is rank-based rather than score-based, which lets
it combine the two heterogeneous score scales (cosine similarity vs.
TF-like keyword scores) without any normalization.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence

from qdrant_client.models import QueryResponse, ScoredPoint, SparseVector

from rag_system.config import SearchConfig
from rag_system.ingest.embedding.embedder import Embedder
from rag_system.ingest.storage.qdrant_store import QdrantStore
from rag_system.ingest.storage.sparse_ids import token_to_index
from rag_system.retrieve.search.errors import EmbeddingError, VectorStoreError
from rag_system.retrieve.search.models import SearchResult, SearchResults

logger = logging.getLogger(__name__)


class HybridSearcher:
    """Perform hybrid (dense + sparse) search on Qdrant.

    Args:
        store: Qdrant store holding the chunk collection.
        config: Search settings (top-K per leg, final K, ...).
        embedder: Embedding client used to embed the query text.  The
            sparse query vector is derived with the same token→index
            mapping as the stored sparse vectors, keeping both sides
            consistent.
    """

    def __init__(
        self,
        store: QdrantStore,
        config: SearchConfig,
        embedder: Embedder,
    ) -> None:
        self._store = store
        self._config = config
        self._embedder = embedder

    def search(self, query: str) -> SearchResults:
        """Run hybrid search for *query* and return the ranked results.

        Raises:
            EmbeddingError: If the query embedding step fails (e.g. the
                embedding server is unreachable, exhausts its retries,
                or returns no dense vector).
            VectorStoreError: If a Qdrant search leg (dense or sparse)
                fails (e.g. the store is closed or the collection is
                missing).
        """
        question = query.strip()
        if not question:
            logger.debug("Empty query — returning no results")
            return SearchResults(items=[], query=query)

        #    Embed the query (dense + sparse in one call).
        try:
            embedded = self._embedder.embed_texts([question])
        except RuntimeError as exc:
            # The embedder wraps exhausted openai API/connection errors
            # (openai.APIError family) in a RuntimeError after its last
            # retry.  Embedding is a hard dependency of search, so this
            # failure is re-raised (as an EmbeddingError) rather than
            # silently degrading to an empty result set.
            logger.error("Embedding failed for query %r: %s", question, exc)
            raise EmbeddingError(question, exc) from exc
        dense_vector = embedded.dense_vectors[0]
        if dense_vector is None:
            # A missing dense vector is a malformed embedder response.
            # Like an embedding exception, this is a hard failure of the
            # embedding step, so it is raised rather than degrading to an
            # empty result set.
            logger.error(
                "Embedding server returned no dense vector for query %r",
                question,
            )
            raise EmbeddingError(question)
        sparse_vector = embedded.sparse_vectors[0] or {}

        #    Dense search (semantic similarity).
        dense_hits = self._dense_search(dense_vector)

        #    Sparse search (keyword matching).  An empty sparse vector is
        #    not an error (the query had no keyword tokens); a Qdrant
        #    failure raises VectorStoreError.
        sparse_hits = self._sparse_search(sparse_vector)

        if not dense_hits and not sparse_hits:
            return SearchResults(items=[], query=query)

        # 4. Merge with RRF and keep the top final_k.
        merged = self._rank_with_rrf(dense_hits, sparse_hits)[: self._config.final_k]
        logger.debug(
            "Hybrid search for %r: %d dense + %d sparse hits → %d results",
            question,
            len(dense_hits),
            len(sparse_hits),
            len(merged),
        )
        return SearchResults(items=merged, query=query)

    # ------------------------------------------------------------------
    # Search legs
    # ------------------------------------------------------------------

    def _dense_search(self, vector: Sequence[float]) -> list[ScoredPoint]:
        """Dense search leg.

        Raises:
            VectorStoreError: If the Qdrant dense query fails.
        """
        try:
            response: QueryResponse = self._store.query_dense(
                vector, limit=self._config.top_k_dense
            )
        except (RuntimeError, ValueError) as exc:
            # The local Qdrant client raises RuntimeError when its
            # instance is closed or storage cannot be loaded, and
            # ValueError when the collection is missing or a query
            # parameter is invalid.  A failing leg is a hard error, so it
            # is re-raised rather than degrading to an empty result set.
            logger.error("Qdrant unavailable for dense search: %s", exc)
            raise VectorStoreError("dense", exc) from exc
        return list(response.points)

    def _sparse_search(self, sparse_vector: dict[str, float]) -> list[ScoredPoint]:
        """Sparse search leg.

        Returns ``[]`` when *sparse_vector* is empty (the query had no
        keyword tokens — not an error).

        Raises:
            VectorStoreError: If the Qdrant sparse query fails.
        """
        if not sparse_vector:
            return []
        pairs = sorted(
            (token_to_index(token), value) for token, value in sparse_vector.items()
        )
        query_vector = SparseVector(
            indices=[index for index, _ in pairs],
            values=[value for _, value in pairs],
        )
        try:
            response = self._store.query_sparse(
                query_vector, limit=self._config.top_k_sparse
            )
        except (RuntimeError, ValueError) as exc:
            # Same local-client failure modes as the dense leg
            # (RuntimeError: closed/loaded storage; ValueError: missing
            # sparse vector space or invalid query).  Re-raised as a hard
            # error rather than degrading to dense-only results.
            logger.error("Qdrant sparse search failed: %s", exc)
            raise VectorStoreError("sparse", exc) from exc
        return list(response.points)

    # ------------------------------------------------------------------
    # Merging
    # ------------------------------------------------------------------

    def _rank_with_rrf(
        self,
        dense_hits: Sequence[ScoredPoint],
        sparse_hits: Sequence[ScoredPoint],
    ) -> list[SearchResult]:
        """Merge two ranked hit lists with Reciprocal Rank Fusion.

        ``RRF_score(doc) = Σ 1 / (rrf_k + rank)`` where *rank* is
        1-based within each list.  A chunk present in both lists gets
        the sum of both terms.  Ties break on chunk id for stable,
        deterministic output.
        """
        rrf_k = self._config.rrf_k
        rrf_scores: dict[str, float] = {}
        raw_scores: dict[str, dict[str, float | None]] = {}
        points: dict[str, ScoredPoint] = {}
        for hits, key in (
            (dense_hits, "dense_score"),
            (sparse_hits, "sparse_score"),
        ):
            for rank, hit in enumerate(hits, start=1):
                chunk_id = str(hit.id)
                rrf_scores[chunk_id] = rrf_scores.get(chunk_id, 0.0) + 1.0 / (
                    rrf_k + rank
                )
                raw_scores.setdefault(
                    chunk_id, {"dense_score": None, "sparse_score": None}
                )[key] = float(hit.score)
                points.setdefault(chunk_id, hit)

        results: list[SearchResult] = []
        for chunk_id, rrf_score in sorted(
            rrf_scores.items(), key=lambda item: (-item[1], item[0])
        ):
            raw = raw_scores[chunk_id]
            payload = points[chunk_id].payload or {}
            results.append(
                SearchResult(
                    chunk_id=chunk_id,
                    chunk_text=payload.get("text", ""),
                    file_path=payload.get("file_path", ""),
                    page_number=int(payload.get("page_number", 0)),
                    rrf_score=rrf_score,
                    dense_score=raw["dense_score"],
                    sparse_score=raw["sparse_score"],
                )
            )
        return results
