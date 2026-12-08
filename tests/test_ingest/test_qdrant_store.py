"""Tests for :class:`QdrantStore`."""

from __future__ import annotations

import logging
import shutil
from pathlib import Path
from types import SimpleNamespace
from uuid import NAMESPACE_URL, uuid5

import pytest
from qdrant_client.models import PayloadSchemaType

from rag_system.ingest.chunking.models import Chunk
from rag_system.ingest.chunking.text_splitter import TextSplitter
from rag_system.ingest.storage.qdrant_store import QdrantStore
from rag_system.ingest.storage.sparse_ids import INDEX_SPACE, token_to_index

# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

TEST_QDRANT_PATH = Path("./.test_qdrant_data")


@pytest.fixture(autouse=True)
def clean_qdrant_data():
    """Remove the Qdrant data directory before and after each test."""
    if TEST_QDRANT_PATH.exists():
        shutil.rmtree(TEST_QDRANT_PATH)
    yield
    if TEST_QDRANT_PATH.exists():
        shutil.rmtree(TEST_QDRANT_PATH)


@pytest.fixture
def store():
    """Return a fresh QdrantStore pointing at an in-process instance."""
    return QdrantStore(
        storage_path=str(TEST_QDRANT_PATH),
        collection_name="test_collection",
        vector_size=768,
        distance="Cosine",
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_chunk(
    idx: int,
    *,
    dense: bool = True,
    sparse: bool = True,
    file_path: str = "doc.pdf",
    source_type: str = "pdf",
    source_root: str = "",
) -> Chunk:
    """Convenience factory for test chunks."""
    chunk_id = uuid5(NAMESPACE_URL, f"{file_path}/1/{idx}")
    return Chunk(
        id=chunk_id,
        text=f"Document chunk number {idx}",
        file_path=file_path,
        page_number=1,
        chunk_index=idx,
        source_type=source_type,
        source_root=source_root,
        dense_vector=[float(idx) * 0.1] * 768 if dense else None,
        sparse_vector={"word": 0.5} if sparse else None,
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


class TestCreateOrLoadCollection:
    def test_creates_collection(self, store):
        assert not store._client.collection_exists(store._collection_name)
        store.create_or_load_collection()
        assert store._client.collection_exists(store._collection_name)

    def test_reuses_existing_collection(self, store, caplog):
        """Creating a collection twice should reuse the existing one."""
        store.create_or_load_collection()
        store.create_or_load_collection()
        # Collection should still exist with the same name
        assert store._client.collection_exists(store._collection_name)
        # No error should have been raised

    def test_create_collection_declares_sparse_by_default(self, store):
        """Default (sparse=True) collections declare a 'sparse' vector space."""
        store.create_or_load_collection()
        info = store._client.get_collection(store._collection_name)
        assert info.config.params.sparse_vectors is not None
        assert "sparse" in info.config.params.sparse_vectors

    def test_create_collection_without_sparse(self, tmp_path):
        """sparse=False collections are created without a sparse space.

        Uses a separate storage path: Qdrant local mode allows only one
        client per storage folder, and the ``store`` fixture holds the lock.
        """
        dense_only = QdrantStore(
            storage_path=str(tmp_path / "qdrant_data"),
            collection_name="test_collection",
            vector_size=768,
            distance="Cosine",
            sparse=False,
        )
        dense_only.create_or_load_collection()
        info = dense_only._client.get_collection("test_collection")
        assert info.config.params.sparse_vectors is None


class TestUpsertChunks:
    def test_upsert_single_chunk(self, store):
        store.create_or_load_collection()
        chunk = _make_chunk(0)
        result = store.upsert_chunks([chunk])
        assert result.upserted == 1
        assert result.success_count == 1  # backwards compat
        assert result.total == 1
        assert result.skipped == []
        assert store.count() == 1

    def test_upsert_multiple_chunks(self, store):
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(5)]
        result = store.upsert_chunks(chunks)
        assert result.upserted == 5
        assert result.total == 5
        assert result.skipped == []
        assert store.count() == 5

    def test_upsert_skips_no_vectors(self, store):
        store.create_or_load_collection()
        chunk_no_vec = Chunk(
            id=uuid5(NAMESPACE_URL, "doc.pdf/1/0"),
            text="no vectors",
            file_path="doc.pdf",
            page_number=1,
            chunk_index=0,
        )
        result = store.upsert_chunks([chunk_no_vec], require_sparse=True)
        assert result.upserted == 0
        assert result.total == 1
        assert len(result.skipped) == 1
        assert "missing dense, sparse" in result.skipped[0].reason
        assert store.count() == 0

    def test_upsert_empty_list(self, store):
        store.create_or_load_collection()
        result = store.upsert_chunks([])
        assert result.upserted == 0
        assert result.total == 0
        assert result.skipped == []

    def test_upsert_dense_only_skipped(self, store):
        """Hybrid mode (require_sparse=True): dense-only chunks are skipped."""
        store.create_or_load_collection()
        chunk = _make_chunk(0, sparse=False)
        result = store.upsert_chunks([chunk], require_sparse=True)
        assert result.upserted == 0
        assert len(result.skipped) == 1
        assert "missing sparse" in result.skipped[0].reason
        assert store.count() == 0

    def test_upsert_sparse_only_skipped(self, store):
        """Dense is always required, even in hybrid mode."""
        store.create_or_load_collection()
        chunk = _make_chunk(0, dense=False)
        result = store.upsert_chunks([chunk], require_sparse=True)
        assert result.upserted == 0
        assert len(result.skipped) == 1
        assert "missing dense" in result.skipped[0].reason
        assert store.count() == 0

    def test_upsert_mixed_filters_correctly(self, store):
        """Hybrid mode: only chunks with both vectors are upserted."""
        store.create_or_load_collection()
        chunks = [
            _make_chunk(0),
            _make_chunk(1, dense=False),  # skipped
            _make_chunk(2, sparse=False),  # skipped
            Chunk(
                id=uuid5(NAMESPACE_URL, "doc.pdf/1/3"),
                text="no vectors",
                file_path="doc.pdf",
                page_number=1,
                chunk_index=3,
            ),  # skipped
        ]
        result = store.upsert_chunks(chunks, require_sparse=True)
        assert result.upserted == 1  # only chunk 0 has both vectors
        assert result.total == 4
        assert len(result.skipped) == 3
        assert store.count() == 1

    # ------------------------------------------------------------------
    # Dense-only mode (require_sparse=False)
    # ------------------------------------------------------------------

    def test_upsert_dense_only_with_require_sparse_false(self, store):
        """require_sparse=False: dense-only chunks are stored."""
        store.create_or_load_collection()
        chunk = _make_chunk(0, sparse=False)
        result = store.upsert_chunks([chunk], require_sparse=False)
        assert result.upserted == 1
        assert result.total == 1
        assert result.skipped == []
        assert store.count() == 1

    def test_upsert_both_vectors_with_require_sparse_false(self, store):
        """require_sparse=False: chunks with both vectors store both."""
        store.create_or_load_collection()
        chunk = _make_chunk(0)
        result = store.upsert_chunks([chunk], require_sparse=False)
        assert result.upserted == 1
        assert result.skipped == []
        assert store.count() == 1
        # Both vector spaces must be present on the stored point
        point = store._client.retrieve(
            collection_name=store._collection_name,
            ids=[chunk.id],
            with_vectors=True,
        )[0]
        assert "dense" in point.vector
        assert "sparse" in point.vector
        assert point.vector["sparse"].indices

    def test_upsert_sparse_only_still_skipped_with_require_sparse_false(self, store):
        """require_sparse=False: dense is still required."""
        store.create_or_load_collection()
        chunk = _make_chunk(0, dense=False)
        result = store.upsert_chunks([chunk], require_sparse=False)
        assert result.upserted == 0
        assert len(result.skipped) == 1
        assert "missing dense" in result.skipped[0].reason
        assert store.count() == 0

    def test_upsert_mixed_with_require_sparse_false(self, store):
        """require_sparse=False: dense-only and both stored, sparse-only skipped."""
        store.create_or_load_collection()
        chunks = [
            _make_chunk(0),  # both -> stored
            _make_chunk(1, dense=False),  # sparse only -> skipped
            _make_chunk(2, sparse=False),  # dense only -> stored
        ]
        result = store.upsert_chunks(chunks, require_sparse=False)
        assert result.upserted == 2
        assert result.total == 3
        assert len(result.skipped) == 1
        assert store.count() == 2

    def test_upsert_dense_only_in_dense_only_collection(self, tmp_path):
        """Dense-only upsert works in a collection created without sparse.

        Uses a separate storage path: Qdrant local mode allows only one
        client per storage folder, and the ``store`` fixture holds the lock.
        """
        dense_only = QdrantStore(
            storage_path=str(tmp_path / "qdrant_data"),
            collection_name="test_collection",
            vector_size=768,
            distance="Cosine",
            sparse=False,
        )
        dense_only.create_or_load_collection()
        result = dense_only.upsert_chunks(
            [_make_chunk(0, sparse=False)], require_sparse=False
        )
        assert result.upserted == 1
        assert result.skipped == []
        assert dense_only.count() == 1

    def test_upsert_overwrites_existing(self, store):
        store.create_or_load_collection()
        chunk1 = _make_chunk(0)
        store.upsert_chunks([chunk1])
        assert store.count() == 1

        # Update the same chunk
        chunk1_updated = Chunk(
            id=chunk1.id,
            text="Updated text",
            file_path="doc.pdf",
            page_number=1,
            chunk_index=0,
            dense_vector=[0.99] * 768,
            sparse_vector={"updated": 1.0},
        )
        store.upsert_chunks([chunk1_updated])
        assert store.count() == 1  # still one point


class TestDeleteChunks:
    def test_delete_single_chunk(self, store):
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)
        chunk_ids = [c.id for c in chunks]

        deleted = store.delete_chunks([chunk_ids[0]])
        assert deleted == 1
        assert store.count() == 2

    def test_delete_multiple_chunks(self, store):
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)
        chunk_ids = [c.id for c in chunks]

        deleted = store.delete_chunks([chunk_ids[0], chunk_ids[1]])
        assert deleted == 2
        assert store.count() == 1

    def test_delete_empty_list(self, store):
        store.create_or_load_collection()
        deleted = store.delete_chunks([])
        assert deleted == 0

    def test_delete_nonexistent(self, store):
        store.create_or_load_collection()
        fake_id = uuid5(NAMESPACE_URL, "nonexistent")
        deleted = store.delete_chunks([fake_id])
        assert deleted == 0  # nonexistent ID was not actually deleted

    def test_delete_concurrent_writes_never_negative(self, store, monkeypatch):
        """Concurrent upserts between the two counts must not yield a
        negative deleted count — the delta is clamped to 0."""
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)

        # Simulate concurrent upserts landing in the window: the
        # collection total jumps from 3 to 9 around our delete.
        counts = iter([3, 9])
        monkeypatch.setattr(store, "count", lambda: next(counts))

        deleted = store.delete_chunks([chunks[0].id])
        assert deleted == 0
        # The requested point was still actually deleted.
        assert store._client.count(store._collection_name).count == 2


class TestCount:
    def test_count_after_upsert(self, store):
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(5)]
        store.upsert_chunks(chunks)
        assert store.count() == 5

    def test_count_returns_none_before_collection(self, store):
        assert store.count() is None


class TestCollectionInfo:
    def test_info_returns_none_before_collection(self, store):
        assert store.collection_info() is None

    def test_info_returns_dict_after_creation(self, store):
        store.create_or_load_collection()
        info = store.collection_info()
        assert info is not None
        assert info["vectors"] == 768
        assert info["distance"] == "COSINE"
        assert info["points_count"] == 0

    def test_info_reflects_upsert_count(self, store):
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)
        info = store.collection_info()
        assert info["points_count"] == 3

    def test_info_points_count_none_falls_back_to_count(self, store, monkeypatch):
        """When CollectionInfo.points_count is None, fall back to an explicit count."""
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)
        real_get_collection = store._client.get_collection

        def get_collection_without_points_count(name, *args, **kwargs):
            info = real_get_collection(name, *args, **kwargs)
            return info.model_copy(update={"points_count": None})

        monkeypatch.setattr(
            store._client, "get_collection", get_collection_without_points_count
        )
        info = store.collection_info()
        assert info["points_count"] == 3


class TestPayloadSchema:
    def test_payload_fields_stored_correctly(self, store):
        """Verify payload fields are correctly stored for a chunk."""
        store.create_or_load_collection()
        chunk = _make_chunk(0)
        store.upsert_chunks([chunk])

        # Retrieve the point and check payload
        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=1,
        )
        record = records[0]
        payload = record.payload
        assert payload["file_path"] == "doc.pdf"
        assert payload["page_number"] == 1
        assert payload["chunk_index"] == 0
        assert "Document chunk number" in payload["text"]


class TestSourceFieldsPayload:
    """``source_type`` / ``source_root`` round-trip through the payload."""

    def test_payload_defaults_for_pdf(self, store):
        """A chunk without the fields set stores the pdf/empty defaults."""
        store.create_or_load_collection()
        store.upsert_chunks([_make_chunk(0)])

        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=1,
        )
        payload = records[0].payload
        assert payload["source_type"] == "pdf"
        assert payload["source_root"] == ""

    def test_payload_carries_html_source_fields(self, store):
        """A chunk with html source fields stores them."""
        store.create_or_load_collection()
        chunk = _make_chunk(
            0,
            file_path="/abs/site_1/page.html",
            source_type="html",
            source_root="/abs/site_1",
        )
        store.upsert_chunks([chunk])

        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=1,
        )
        payload = records[0].payload
        assert payload["source_type"] == "html"
        assert payload["source_root"] == "/abs/site_1"


class TestPayloadSchemaIndexes:
    def test_payload_schema_includes_source_fields(self):
        """The schema declares both new fields as keyword indexes."""
        assert QdrantStore._PAYLOAD_SCHEMA["source_type"] == (
            PayloadSchemaType.KEYWORD
        )
        assert QdrantStore._PAYLOAD_SCHEMA["source_root"] == (
            PayloadSchemaType.KEYWORD
        )

    def test_fresh_collection_creates_indexes_for_source_fields(
        self, store, monkeypatch
    ):
        """Fresh creation indexes every _PAYLOAD_SCHEMA field, incl. the new ones."""
        calls: list[str] = []
        real_create = store._client.create_payload_index

        def spy(**kwargs):
            calls.append(kwargs["field_name"])
            real_create(**kwargs)

        monkeypatch.setattr(
            store._client, "create_payload_index", spy, raising=False
        )
        store.create_or_load_collection()

        assert "source_type" in calls
        assert "source_root" in calls


class TestMigratePayloadIndexes:
    """Best-effort migration when reusing a pre-existing collection."""

    @staticmethod
    def _fake_info(payload_schema: dict) -> SimpleNamespace:
        """Only ``payload_schema`` is accessed by the migration."""
        return SimpleNamespace(payload_schema=payload_schema)

    def test_missing_fields_get_indexes_created(self, store, monkeypatch, caplog):
        store.create_or_load_collection()
        monkeypatch.setattr(
            store._client,
            "get_collection",
            lambda name, *a, **kw: self._fake_info({"file_path": object()}),
            raising=False,
        )
        created: list[str] = []
        monkeypatch.setattr(
            store._client,
            "create_payload_index",
            lambda **kw: created.append(kw["field_name"]) or None,
            raising=False,
        )

        store.create_or_load_collection()

        assert sorted(created) == ["source_root", "source_type"]

    def test_no_migration_when_both_present(self, store, monkeypatch):
        store.create_or_load_collection()
        monkeypatch.setattr(
            store._client,
            "get_collection",
            lambda name, *a, **kw: self._fake_info(
                {"source_type": object(), "source_root": object()}
            ),
            raising=False,
        )
        monkeypatched = False

        def fail(**kwargs):
            nonlocal monkeypatched
            monkeypatched = True

        monkeypatch.setattr(
            store._client, "create_payload_index", fail, raising=False
        )

        store.create_or_load_collection()
        assert not monkeypatched

    def test_only_creates_indexes_for_fields_that_are_missing(
        self, store, monkeypatch
    ):
        store.create_or_load_collection()
        monkeypatch.setattr(
            store._client,
            "get_collection",
            lambda name, *a, **kw: self._fake_info({"source_type": object()}),
            raising=False,
        )
        created: list[str] = []
        monkeypatch.setattr(
            store._client,
            "create_payload_index",
            lambda **kw: created.append(kw["field_name"]) or None,
            raising=False,
        )

        store.create_or_load_collection()

        assert created == ["source_root"]

    def test_index_creation_failure_is_swallowed(self, store, monkeypatch, caplog):
        """A failure creating an index is WARNING and non-fatal."""
        store.create_or_load_collection()
        monkeypatch.setattr(
            store._client,
            "get_collection",
            lambda name, *a, **kw: self._fake_info({}),
            raising=False,
        )

        def raise_on_create(**kwargs):
            raise RuntimeError("index creation failed")

        monkeypatch.setattr(
            store._client, "create_payload_index", raise_on_create, raising=False
        )
        with caplog.at_level(logging.WARNING, logger="rag_system.ingest.storage.qdrant_store"):
            store.create_or_load_collection()  # must not raise

        assert "index creation failed" in caplog.text

    def test_get_collection_failure_is_swallowed(self, store, monkeypatch, caplog):
        """A failure reading collection info is WARNING and non-fatal."""
        store.create_or_load_collection()

        def raise_on_get(name, *a, **kw):
            raise RuntimeError("get collection failed")

        monkeypatch.setattr(
            store._client, "get_collection", raise_on_get, raising=False
        )
        monkeypatched = False

        def spy_create(**kwargs):
            nonlocal monkeypatched
            monkeypatched = True

        monkeypatch.setattr(
            store._client, "create_payload_index", spy_create, raising=False
        )
        with caplog.at_level(logging.WARNING, logger="rag_system.ingest.storage.qdrant_store"):
            store.create_or_load_collection()  # must not raise

        assert not monkeypatched
        assert "get collection failed" in caplog.text


class TestDeleteBySourceRoot:
    def test_delete_by_source_root_leaves_other_roots(self, store):
        """Delete all chunks of one root; other roots' chunks survive."""
        store.create_or_load_collection()
        chunks = [
            _make_chunk(0, file_path="/abs/site_1/a.html", source_type="html",
                       source_root="/abs/site_1"),
            _make_chunk(1, file_path="/abs/site_1/b.html", source_type="html",
                       source_root="/abs/site_1"),
            _make_chunk(0, file_path="/abs/site_2/a.html", source_type="html",
                       source_root="/abs/site_2"),
            _make_chunk(0, file_path="doc.pdf"),  # PDF: source_root ""
        ]
        store.upsert_chunks(chunks)
        assert store.count() == 4

        deleted = store.delete_chunks_by_source_root("/abs/site_1")
        assert deleted == 2
        assert store.count() == 2

        records, _ = store._client.scroll(
            collection_name=store._collection_name, limit=10
        )
        remaining = {r.payload["source_root"] for r in records}
        assert remaining == {"/abs/site_2", ""}

    def test_delete_by_source_root_excludes_file_paths(self, store):
        """``exclude_file_paths`` keeps the named files' chunks — the
        post-set orphan sweep: the set's own files were handled per
        file, so only renamed/removed files' chunks are swept."""
        store.create_or_load_collection()
        chunks = [
            _make_chunk(0, file_path="/abs/site_1/a.html", source_type="html",
                       source_root="/abs/site_1"),
            _make_chunk(1, file_path="/abs/site_1/b.html", source_type="html",
                       source_root="/abs/site_1"),
            _make_chunk(0, file_path="/abs/site_1/removed.html",
                       source_type="html", source_root="/abs/site_1"),
            _make_chunk(0, file_path="/abs/site_2/a.html", source_type="html",
                       source_root="/abs/site_2"),
        ]
        store.upsert_chunks(chunks)
        assert store.count() == 4

        deleted = store.delete_chunks_by_source_root(
            "/abs/site_1",
            exclude_file_paths=["/abs/site_1/a.html", "/abs/site_1/b.html"],
        )
        # Only the renamed/removed file's chunk is swept.
        assert deleted == 1
        assert store.count() == 3

        records, _ = store._client.scroll(
            collection_name=store._collection_name, limit=10
        )
        remaining = {r.payload["file_path"] for r in records}
        assert remaining == {
            "/abs/site_1/a.html",
            "/abs/site_1/b.html",
            "/abs/site_2/a.html",
        }

    def test_delete_by_source_root_empty_exclude_list_deletes_all(self, store):
        """An empty ``exclude_file_paths`` list behaves like no exclusion."""
        store.create_or_load_collection()
        store.upsert_chunks(
            [
                _make_chunk(0, file_path="/abs/site_1/a.html", source_type="html",
                            source_root="/abs/site_1"),
                _make_chunk(1, file_path="/abs/site_1/b.html", source_type="html",
                            source_root="/abs/site_1"),
            ]
        )

        deleted = store.delete_chunks_by_source_root(
            "/abs/site_1", exclude_file_paths=[]
        )
        assert deleted == 2
        assert store.count() == 0

    def test_delete_by_source_root_no_match(self, store):
        """Deleting a root with no matching chunks returns 0."""
        store.create_or_load_collection()
        store.upsert_chunks(
            [_make_chunk(0, source_type="html", source_root="/abs/site_1")]
        )
        deleted = store.delete_chunks_by_source_root("/abs/other")
        assert deleted == 0
        assert store.count() == 1

    def test_delete_by_source_root_empty_string_deletes_nothing(self, store):
        """An empty source_root must not delete: PDF chunks store ''."""
        store.create_or_load_collection()
        store.upsert_chunks(
            [
                _make_chunk(0, file_path="doc.pdf"),  # source_root ""
                _make_chunk(1, source_type="html",
                            source_root="/abs/site_1"),
            ]
        )
        assert store.count() == 2

        deleted = store.delete_chunks_by_source_root("")
        assert deleted == 0
        assert store.count() == 2  # PDF chunks (and everything else) survive

    def test_delete_by_source_root_concurrent_writes_never_negative(
        self, store, monkeypatch
    ):
        """Concurrent upserts between the two counts must not yield a
        negative deleted count — the delta is clamped to 0."""
        store.create_or_load_collection()
        chunks = [
            _make_chunk(i, source_type="html", source_root="/abs/site_1")
            for i in range(3)
        ]
        store.upsert_chunks(chunks)

        # Simulate concurrent upserts landing in the window: the
        # collection total jumps from 3 to 9 around our delete.
        counts = iter([3, 9])
        monkeypatch.setattr(store, "count", lambda: next(counts))

        deleted = store.delete_chunks_by_source_root("/abs/site_1")
        assert deleted == 0
        # The set's chunks were still actually deleted.
        assert store._client.count(store._collection_name).count == 0


class TestSparseIdMapping:
    """The token→index mapping must be stable and corpus-wide."""

    def test_same_token_same_index(self):
        """The same token must map to the same index on every call."""
        assert token_to_index("banana") == token_to_index("banana")

    def test_index_independent_of_position_and_neighbors(self):
        """A token's index must not depend on where it sits or what
        other tokens are present in the same chunk."""
        alone = token_to_index("banana")
        among_others_a = QdrantStore._dict_to_sparse_vector(
            {"apple": 1.0, "banana": 0.5, "cherry": 0.3}
        ).indices
        among_others_b = QdrantStore._dict_to_sparse_vector(
            {"zebra": 1.0, "banana": 0.5}
        ).indices
        assert alone in among_others_a
        assert alone in among_others_b

    def test_same_token_same_index_across_chunks(self):
        """Two chunks with different token sets but sharing a token must
        assign that token the same index (the bug C1 fixes)."""
        vec_a = QdrantStore._dict_to_sparse_vector({"apple": 1.0, "banana": 0.5})
        vec_b = QdrantStore._dict_to_sparse_vector({"banana": 0.9, "cherry": 0.3})

        idx_in_a = vec_a.indices[vec_a.values.index(0.5)]
        idx_in_b = vec_b.indices[vec_b.values.index(0.9)]
        assert idx_in_a == idx_in_b == token_to_index("banana")

    def test_index_stable_and_in_range(self):
        """Indices are deterministic, non-negative, and within the hash space."""
        for token in ["apple", "banana", "the", "ünïcødé", "x_1"]:
            idx = token_to_index(token)
            assert idx == token_to_index(token)
            assert 0 <= idx < INDEX_SPACE

    def test_distinct_tokens_distinct_indices(self):
        """Different tokens should not collide (4-byte hash space)."""
        tokens = ["apple", "banana", "cherry", "datil", "the", "quick", "brown"]
        indices = {token_to_index(t) for t in tokens}
        assert len(indices) == len(tokens)


class TestSparseVector:
    def test_sparse_vector_stored_correctly(self, store):
        """Verify sparse vector indices and values are stored."""
        store.create_or_load_collection()
        chunk = Chunk(
            id=uuid5(NAMESPACE_URL, "doc.pdf/1/0"),
            text="test",
            file_path="doc.pdf",
            page_number=1,
            chunk_index=0,
            dense_vector=[0.1] * 768,
            sparse_vector={"alpha": 1.0, "beta": 0.5, "gamma": 0.3},
        )
        store.upsert_chunks([chunk])

        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=1,
            with_vectors=["sparse"],
        )
        record = records[0]
        sparse_vec = record.vector.get("sparse")
        assert sparse_vec is not None
        assert len(sparse_vec.indices) == 3
        assert sorted(sparse_vec.values) == [0.3, 0.5, 1.0]

    def test_stored_indices_are_corpus_wide_hash(self, store):
        """Stored indices must be the stable token hashes, sorted ascending."""
        store.create_or_load_collection()
        tokens = {"alpha": 1.0, "beta": 0.5, "gamma": 0.3}
        chunk = Chunk(
            id=uuid5(NAMESPACE_URL, "doc.pdf/1/0"),
            text="test",
            file_path="doc.pdf",
            page_number=1,
            chunk_index=0,
            dense_vector=[0.1] * 768,
            sparse_vector=tokens,
        )
        store.upsert_chunks([chunk])

        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=1,
            with_vectors=["sparse"],
        )
        sparse_vec = records[0].vector.get("sparse")
        expected_pairs = sorted(((token_to_index(t), s) for t, s in tokens.items()))
        assert list(sparse_vec.indices) == [i for i, _ in expected_pairs]
        assert list(sparse_vec.values) == [s for _, s in expected_pairs]

    def test_shared_token_same_index_across_stored_chunks(self, store):
        """End-to-end: two stored chunks sharing a token must store the
        same sparse index for it (C1 regression test)."""
        store.create_or_load_collection()
        chunk_a = Chunk(
            id=uuid5(NAMESPACE_URL, "doc.pdf/1/0"),
            text="a",
            file_path="doc.pdf",
            page_number=1,
            chunk_index=0,
            dense_vector=[0.1] * 768,
            sparse_vector={"apple": 1.0, "banana": 0.5},
        )
        chunk_b = Chunk(
            id=uuid5(NAMESPACE_URL, "doc.pdf/1/1"),
            text="b",
            file_path="doc.pdf",
            page_number=1,
            chunk_index=1,
            dense_vector=[0.2] * 768,
            sparse_vector={"banana": 0.9, "cherry": 0.3},
        )
        store.upsert_chunks([chunk_a, chunk_b])

        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=2,
            with_vectors=["sparse"],
        )
        by_index = {r.payload["chunk_index"]: r for r in records}

        sparse_a = by_index[0].vector.get("sparse")
        sparse_b = by_index[1].vector.get("sparse")

        idx_a = sparse_a.indices[sparse_a.values.index(0.5)]
        idx_b = sparse_b.indices[sparse_b.values.index(0.9)]
        assert idx_a == idx_b == token_to_index("banana")


class TestDeleteByFilePath:
    def test_delete_by_file_path(self, store):
        """Delete all chunks for a specific file path."""
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)
        assert store.count() == 3

        # Delete all chunks for this file
        store.delete_chunks_by_file_path("doc.pdf")
        assert store.count() == 0

    def test_delete_by_file_path_multiple_files(self, store):
        """Delete only chunks for one file, leaving others intact."""
        store.create_or_load_collection()

        # Chunks for doc1.pdf
        doc1_chunks = [
            Chunk(
                id=uuid5(NAMESPACE_URL, f"doc1.pdf/1/{i}"),
                text=f"doc1 chunk {i}",
                file_path="doc1.pdf",
                page_number=1,
                chunk_index=i,
                dense_vector=[0.1] * 768,
                sparse_vector={"doc1": 0.5},
            )
            for i in range(2)
        ]

        # Chunks for doc2.pdf
        doc2_chunks = [
            Chunk(
                id=uuid5(NAMESPACE_URL, f"doc2.pdf/1/{i}"),
                text=f"doc2 chunk {i}",
                file_path="doc2.pdf",
                page_number=1,
                chunk_index=i,
                dense_vector=[0.2] * 768,
                sparse_vector={"doc2": 0.5},
            )
            for i in range(2)
        ]

        store.upsert_chunks(doc1_chunks + doc2_chunks)
        assert store.count() == 4

        # Delete only doc1.pdf chunks
        store.delete_chunks_by_file_path("doc1.pdf")
        assert store.count() == 2

    def test_delete_by_file_path_no_match(self, store):
        """Deleting by file_path that doesn't exist should not error."""
        store.create_or_load_collection()
        store.delete_chunks_by_file_path("nonexistent.pdf")
        # Collection exists but has no points
        assert store.count() == 0

    def test_delete_by_file_path_concurrent_writes_never_negative(
        self, store, monkeypatch
    ):
        """Concurrent upserts between the two counts must not yield a
        negative deleted count — the delta is clamped to 0."""
        store.create_or_load_collection()
        chunks = [_make_chunk(i) for i in range(3)]
        store.upsert_chunks(chunks)

        # Simulate concurrent upserts landing in the window: the
        # collection total jumps from 3 to 9 around our delete.
        counts = iter([3, 9])
        monkeypatch.setattr(store, "count", lambda: next(counts))

        deleted = store.delete_chunks_by_file_path("doc.pdf")
        assert deleted == 0
        # The file's chunks were still actually deleted.
        assert store._client.count(store._collection_name).count == 0


class TestFileHash:
    def test_compute_file_hash(self, store, tmp_path):
        """File hash should be deterministic for same content."""
        test_file = tmp_path / "test.txt"
        test_file.write_text("hello world")

        hash1 = TextSplitter._compute_file_hash(str(test_file))
        hash2 = TextSplitter._compute_file_hash(str(test_file))

        assert hash1 == hash2
        assert len(hash1) == 64  # SHA-256 hex digest length

    def test_compute_file_hash_different_content(self, store, tmp_path):
        """Different file content should produce different hashes."""
        file1 = tmp_path / "file1.txt"
        file2 = tmp_path / "file2.txt"
        file1.write_text("content A")
        file2.write_text("content B")

        assert TextSplitter._compute_file_hash(
            str(file1)
        ) != TextSplitter._compute_file_hash(str(file2))

    def test_compute_file_hash_nonexistent(self, store):
        """Non-existent file should return empty hash."""
        assert TextSplitter._compute_file_hash("/nonexistent/file.pdf") == ""

    def test_file_hash_stored_in_payload(self, store, tmp_path):
        """File hash should be stored in chunk payload."""
        store.create_or_load_collection()

        # Create a test file and compute its hash
        test_file = tmp_path / "test.pdf"
        test_file.write_text("test content")
        expected_hash = TextSplitter._compute_file_hash(str(test_file))

        chunk = Chunk(
            id=uuid5(NAMESPACE_URL, "test.pdf/1/0"),
            text="test chunk",
            file_path=str(test_file),
            page_number=1,
            chunk_index=0,
            file_hash=expected_hash,
            dense_vector=[0.1] * 768,
            sparse_vector={"test": 1.0},
        )
        store.upsert_chunks([chunk])

        records, _ = store._client.scroll(
            collection_name=store._collection_name,
            limit=1,
        )
        assert records[0].payload["file_hash"] == expected_hash
