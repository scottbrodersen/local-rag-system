"""In-process Qdrant vector store for chunk persistence.

Manages a Qdrant collection backed by on-disk storage with both
dense (semantic) and sparse (keyword) vector spaces.
"""

from __future__ import annotations

import logging
import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, ClassVar

from qdrant_client import QdrantClient
from qdrant_client.models import (
    Distance,
    PayloadSchemaType,
    PointStruct,
    QueryResponse,
    SparseIndexParams,
    SparseVector,
    SparseVectorParams,
    VectorParams,
)

from rag_system.ingest.chunking.models import Chunk
from rag_system.ingest.storage.sparse_ids import token_to_index

logger = logging.getLogger(__name__)


@dataclass
class SkippedChunk:
    """Details about a chunk that was skipped during upsert."""

    chunk_id: str
    reason: str


@dataclass
class UpsertResult:
    """Result of an upsert operation."""

    upserted: int
    """Number of chunks successfully stored."""

    skipped: list[SkippedChunk]
    """Chunks that were skipped and why."""

    total: int
    """Total number of chunks provided to upsert."""

    @property
    def success_count(self) -> int:
        """Alias for ``upserted`` for backwards compatibility."""
        return self.upserted


# Mapping from config string to qdrant Distance enum
_DISTANCE_MAP: dict[str, Distance] = {
    "Cosine": Distance.COSINE,
    "DotProduct": Distance.DOT,
    "Euclidean": Distance.EUCLID,
}


class QdrantStore:
    """Manage an in-process Qdrant instance for RAG chunk storage.

    Parameters
    ----------
    storage_path :
        Directory on disk where Qdrant persists its data.
    collection_name :
        Name of the Qdrant collection to use (created if missing).
    vector_size :
        Dimensionality of the dense embedding vectors.
    distance :
        Distance metric for the dense vectors.
    sparse :
        Whether to declare a sparse vector space on the collection
        (``False`` when ``embedding.sparse`` is disabled, i.e. dense-only
        ingestion and search).
    """

    # Payload field types for schema-based querying
    _PAYLOAD_SCHEMA: ClassVar[dict[str, PayloadSchemaType]] = {
        "file_path": PayloadSchemaType.KEYWORD,
        "file_hash": PayloadSchemaType.KEYWORD,
        "page_number": PayloadSchemaType.INTEGER,
        "chunk_index": PayloadSchemaType.INTEGER,
        "text": PayloadSchemaType.TEXT,
        "source_type": PayloadSchemaType.KEYWORD,
        "source_root": PayloadSchemaType.KEYWORD,
    }

    def __init__(
        self,
        storage_path: str = "./qdrant_data",
        collection_name: str = "rag_chunks",
        vector_size: int = 768,
        distance: str = "Cosine",
        timeout: int = 30,
        sparse: bool = True,
    ) -> None:
        self._storage_path = str(Path(storage_path).resolve())
        self._collection_name = collection_name
        self._vector_size = vector_size
        self._distance = _DISTANCE_MAP.get(distance, Distance.COSINE)
        self._timeout = timeout
        self._sparse = sparse

        # In-process Qdrant with on-disk persistence
        self._client = QdrantClient(
            path=self._storage_path,
            force_disable_check_same_thread=False,
            timeout=timeout,
        )

    # ------------------------------------------------------------------
    # Collection management
    # ------------------------------------------------------------------

    def create_or_load_collection(self) -> None:
        """Create the collection if it does not exist, or reconnect to it.

        Always configures the dense vector space; the sparse vector space
        is only declared when the store was created with ``sparse=True``,
        so hybrid (semantic + keyword) search is available exactly when
        it is configured.
        """
        if self._client.collection_exists(self._collection_name):
            logger.info(
                "Collection '%s' already exists — reusing", self._collection_name
            )
            self._migrate_payload_indexes()
            return

        logger.info(
            "Creating collection '%s' with dense (%d-d, %s)%s vectors …",
            self._collection_name,
            self._vector_size,
            self._distance.name,
            " + sparse" if self._sparse else "",
        )

        dense_config = VectorParams(
            size=self._vector_size,
            distance=self._distance,
        )

        sparse_vectors_config: dict[str, SparseVectorParams] | None = None
        if self._sparse:
            sparse_vectors_config = {
                "sparse": SparseVectorParams(
                    index=SparseIndexParams(
                        full_scan_threshold=100,
                    ),
                ),
            }

        self._client.create_collection(
            collection_name=self._collection_name,
            vectors_config={"dense": dense_config},
            sparse_vectors_config=sparse_vectors_config,
        )

        # Define payload schema for typed filtering
        # Suppress the "payload indexes have no effect in local Qdrant" warning
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for field_name, field_type in self._PAYLOAD_SCHEMA.items():
                self._client.create_payload_index(
                    collection_name=self._collection_name,
                    field_name=field_name,
                    field_schema=field_type,
                )

        logger.info("Collection '%s' created successfully", self._collection_name)

    def _migrate_payload_indexes(self) -> None:
        """Best-effort migration of an existing collection.

        Ensures the ``source_type`` and ``source_root`` keyword indexes
        (added for HTML ingestion) exist on collections that predate
        them.  The payload index schema is read from the top-level
        ``CollectionInfo.payload_schema`` attribute — in qdrant-client
        1.20 it is *not* under ``.config``, which has no such attribute.

        Only the two new fields are checked; pre-existing indexes are
        left untouched.  Payload *values* are stored regardless of
        indexes (local Qdrant payload indexes are advisory), so any
        failure here is logged at WARNING and is non-fatal.
        """
        try:
            info = self._client.get_collection(self._collection_name)
            existing = info.payload_schema or {}
        except Exception as exc:  # noqa: BLE001 — intentional catch-all: migration is best-effort and non-fatal
            logger.warning(
                "Payload index migration for '%s' skipped — could not read"
                " collection info: %s",
                self._collection_name,
                exc,
            )
            return

        missing = [
            name
            for name in ("source_type", "source_root")
            if name not in existing
        ]
        if not missing:
            return

        created = []
        for name in missing:
            try:
                # Suppress the "payload indexes have no effect in local
                # Qdrant" warning, as in create_or_load_collection
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    self._client.create_payload_index(
                        collection_name=self._collection_name,
                        field_name=name,
                        field_schema=PayloadSchemaType.KEYWORD,
                    )
                created.append(name)
            except Exception as exc:  # noqa: BLE001 — intentional catch-all: local Qdrant payload indexes are advisory
                logger.warning(
                    "Failed to create payload index '%s' on existing"
                    " collection '%s' (non-fatal — payload values are"
                    " still stored): %s",
                    name,
                    self._collection_name,
                    exc,
                )
        if created:
            logger.info(
                "Added missing payload index(es) %s to existing collection"
                " '%s'",
                created,
                self._collection_name,
            )

    # ------------------------------------------------------------------
    # Upsert chunks
    # ------------------------------------------------------------------

    def upsert_chunks(
        self,
        chunks: list[Chunk],
        *,
        require_sparse: bool = True,
    ) -> UpsertResult:
        """Add or update chunks in the collection.

        Parameters
        ----------
        chunks :
            Chunks with ``dense_vector`` and optionally ``sparse_vector``.
        require_sparse :
            When ``True`` (default), a chunk is stored only if it has
            **both** a dense and a sparse vector (hybrid search mode).
            When ``False`` (``embedding.sparse: false``), a chunk is
            stored as long as it has a dense vector; a sparse vector is
            attached only when present.

        Returns
        -------
        UpsertResult
            Structured result with upserted count and details about
            any chunks that were skipped (missing required vectors).
        """
        if not chunks:
            logger.warning("No chunks to upsert")
            return UpsertResult(upserted=0, skipped=[], total=len(chunks))

        points: list[PointStruct] = []
        skipped: list[SkippedChunk] = []

        for chunk in chunks:
            # Build dense vector payload
            dense_vec: list[float] | None = None
            if chunk.dense_vector is not None:
                dense_vec = chunk.dense_vector

            # Build sparse vector payload
            sparse_vec: SparseVector | None = None
            if chunk.sparse_vector and chunk.sparse_vector:
                sparse_vec = self._dict_to_sparse_vector(chunk.sparse_vector)

            # A dense vector is always required; a sparse one is required
            # only in hybrid mode (``require_sparse=True``).
            missing = []
            if dense_vec is None:
                missing.append("dense")
            if sparse_vec is None and require_sparse:
                missing.append("sparse")
            if missing:
                skipped.append(
                    SkippedChunk(
                        chunk_id=str(chunk.id),
                        reason=f"missing {', '.join(missing)} vector",
                    )
                )
                continue

            vector: dict[str, Any] = {"dense": dense_vec}
            if sparse_vec is not None:
                vector["sparse"] = sparse_vec

            point = PointStruct(
                id=chunk.id,
                vector=vector,
                payload=self._chunk_to_payload(chunk),
            )
            points.append(point)

        if not points:
            logger.warning("No chunks with valid vectors to upsert")
            return UpsertResult(upserted=0, skipped=skipped, total=len(chunks))

        self._client.upsert(
            collection_name=self._collection_name,
            points=points,
        )

        logger.info("Upserted %d points into '%s'", len(points), self._collection_name)
        return UpsertResult(upserted=len(points), skipped=skipped, total=len(chunks))

    # ------------------------------------------------------------------
    # Delete chunks
    # ------------------------------------------------------------------

    def delete_chunks(self, chunk_ids: list[str]) -> int:
        """Delete chunks by their IDs.

        Parameters
        ----------
        chunk_ids :
            Chunk IDs to delete.

        Returns
        -------
        int
            Actual number of points deleted.
        """
        if not chunk_ids:
            return 0

        before = self.count()
        self._client.delete(
            collection_name=self._collection_name,
            points_selector=chunk_ids,
        )
        after = self.count()

        # The delta is an inference from two separate counts, so a
        # concurrent writer between them can skew it.  Clamp to 0 so the
        # reported count is never negative.
        deleted = max(0, (before or 0) - (after or 0))
        logger.info(
            "Deleted %d of %d point(s) from '%s'",
            deleted,
            len(chunk_ids),
            self._collection_name,
        )
        return deleted

    # ------------------------------------------------------------------
    # Status
    # ------------------------------------------------------------------

    def collection_info(self) -> dict[str, Any] | None:
        """Return collection info if it exists, else ``None``."""
        if not self._client.collection_exists(self._collection_name):
            return None
        info = self._client.get_collection(self._collection_name)
        vectors = info.config.params.vectors
        # Named vectors: vectors is a dict; unnamed: it's a VectorParams object
        if isinstance(vectors, dict):
            dense_params = vectors.get("dense", {})
            vector_size = dense_params.size if hasattr(dense_params, "size") else None
            distance = (
                dense_params.distance.name
                if hasattr(dense_params, "distance")
                else None
            )
        elif vectors is not None:
            vector_size = vectors.size
            distance = vectors.distance.name
        else:
            vector_size = None
            distance = None
        points_count = info.points_count
        if points_count is None:
            # CollectionInfo.points_count is optional; fall back to an explicit count
            points_count = self.count()
        return {
            "points_count": points_count,
            "vectors": vector_size,
            "distance": distance,
        }

    def query_dense(self, vector: Sequence[float], limit: int = 10) -> QueryResponse:
        """Run a dense vector search over the collection.

        Args:
            vector: Query vector (must match the stored vector size).
            limit: Maximum number of scored points to return.

        Returns:
            Qdrant query response; ``.points`` holds the scored hits.

        Raises:
            ValueError: When the collection does not exist or a query
                parameter is invalid.
            RuntimeError: When the local client is closed or its storage
                cannot be loaded. Callers decide how to degrade.
        """
        return self._client.query_points(
            self._collection_name,
            query=list(vector),
            using="dense",
            limit=limit,
        )

    def query_sparse(self, vector: SparseVector, limit: int = 10) -> QueryResponse:
        """Run a sparse (keyword) vector search over the collection.

        Args:
            vector: Sparse query vector using the same token→index mapping
                as the stored sparse vectors (see ``sparse_ids``).
            limit: Maximum number of scored points to return.

        Returns:
            Qdrant query response; ``.points`` holds the scored hits.

        Raises:
            ValueError: When the sparse vector space is unavailable or a
                query parameter is invalid.
            RuntimeError: When the local client is closed or its storage
                cannot be loaded. Callers decide how to degrade.
        """
        return self._client.query_points(
            self._collection_name,
            query=vector,
            using="sparse",
            limit=limit,
        )

    def count(self) -> int | None:
        """Return the number of points in the collection, or ``None`` if not created."""
        if not self._client.collection_exists(self._collection_name):
            return None
        return self._client.count(self._collection_name).count

    def close(self) -> None:
        """Close the underlying client and release local resources."""
        self._client.close()

    # ------------------------------------------------------------------
    # Chunk deletion by file path
    # ------------------------------------------------------------------

    def delete_chunks_by_file_path(self, file_path: str) -> int:
        """Delete all chunks for a given file.

        Useful when a file is updated: delete old chunks first,
        then re-process and upsert the new version.

        Parameters
        ----------
        file_path :
            The file path whose chunks should be removed.

        Returns
        -------
        int
            Actual number of points deleted.
        """
        from qdrant_client.models import FieldCondition, Filter, MatchValue

        before = self.count()

        deletion_filter = Filter(
            must=[
                FieldCondition(
                    key="file_path",
                    match=MatchValue(value=file_path),
                )
            ],
        )

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=deletion_filter,
        )

        after = self.count()
        # The delta is an inference from two separate counts, so a
        # concurrent writer between them can skew it.  Clamp to 0 so the
        # reported count is never negative.
        deleted = max(0, (before or 0) - (after or 0))
        logger.info("Deleted %d chunk(s) for file '%s'", deleted, file_path)
        return deleted

    def delete_chunks_by_source_root(
        self, source_root: str, exclude_file_paths: Sequence[str] | None = None
    ) -> int:
        """Delete all chunks belonging to an HTML source set.

        The set identity is the resolved folder stored in the
        ``source_root`` payload field (see the HTML ingestion plan,
        Task 8).  Deleting by ``source_root`` also removes chunks of
        renamed or removed files, which per-file ``file_path``
        deletion cannot see.

        Parameters
        ----------
        source_root :
            The resolved folder whose chunks should be removed.
        exclude_file_paths :
            File paths whose chunks must be kept: the filter matches
            ``source_root`` but skips these files (``must_not``).
            Used for the post-set orphan sweep — the set's own files
            have already been handled per file (deleted then upserted,
            or kept intact because they failed), so the sweep may only
            remove chunks of files that are no longer in the set.

        Returns
        -------
        int
            Actual number of points deleted.
        """
        # Guard: PDF chunks store ``source_root: ""``, so an empty
        # match would wipe every PDF chunk.  Never delete on "".
        if not source_root:
            logger.warning(
                "Refusing to delete by empty source_root (would match all"
                " PDF chunks)"
            )
            return 0

        from qdrant_client.models import FieldCondition, Filter, MatchAny, MatchValue

        before = self.count()

        must_not = (
            [
                FieldCondition(
                    key="file_path",
                    match=MatchAny(any=list(exclude_file_paths)),
                )
            ]
            if exclude_file_paths
            else []
        )

        deletion_filter = Filter(
            must=[
                FieldCondition(
                    key="source_root",
                    match=MatchValue(value=source_root),
                )
            ],
            must_not=must_not,
        )

        self._client.delete(
            collection_name=self._collection_name,
            points_selector=deletion_filter,
        )

        after = self.count()
        # The delta is an inference from two separate counts, so a
        # concurrent writer between them can skew it.  Clamp to 0 so the
        # reported count is never negative.
        deleted = max(0, (before or 0) - (after or 0))
        logger.info(
            "Deleted %d chunk(s) for source root '%s'", deleted, source_root
        )
        return deleted

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_to_payload(chunk: Chunk) -> dict[str, Any]:
        """Map a ``Chunk`` to a Qdrant payload dict."""
        return {
            "file_path": chunk.file_path,
            "file_hash": chunk.file_hash if hasattr(chunk, "file_hash") else "",
            "page_number": chunk.page_number,
            "chunk_index": chunk.chunk_index,
            "text": chunk.text,
            "source_type": chunk.source_type,
            "source_root": chunk.source_root,
        }

    @staticmethod
    def _dict_to_sparse_vector(
        sparse_dict: dict[str, float],
    ) -> SparseVector:
        """Convert a ``{token: score}`` dict to a ``SparseVector``.

        The sparse vector format requires parallel ``indices`` (int)
        and ``values`` (float) lists.  Tokens are mapped to integer
        indices via :func:`token_to_index` — a stable, corpus-wide hash
        — so the same token always produces the same index in every
        chunk and in every query vector.  (Mapping tokens to
        per-document positions ``0..n-1`` would make sparse search
        match the wrong tokens across chunks.)  Pairs are sorted by
        index for a canonical representation.
        """
        if not sparse_dict:
            return SparseVector(indices=[], values=[])

        pairs = sorted(
            ((token_to_index(token), score) for token, score in sparse_dict.items()),
            key=lambda p: p[0],
        )

        return SparseVector(
            indices=[idx for idx, _ in pairs],
            values=[score for _, score in pairs],
        )
