"""Tests for rag_system.ingest.pipeline — pipeline orchestration."""

from __future__ import annotations

import logging
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

from rag_system.config import Config
from rag_system.ingest.pipeline import (
    _collect_document_paths,
    _group_html_sets,
    _print_summary,
    _resolve_document_paths,
    parse_args,
    run_pipeline,
)
from rag_system.ingest.storage.qdrant_store import SkippedChunk, UpsertResult

# ------------------------------------------------------------------
# _collect_document_paths tests
# ------------------------------------------------------------------


class TestCollectDocumentPaths:
    """Tests for the _collect_document_paths helper.

    The helper returns ``(doc_paths, html_roots)``; tests that only
    exercise the original PDF semantics unpack and ignore the (empty)
    ``html_roots``.
    """

    def test_filters_pdf_only(self, tmp_path):
        """Only .pdf files should be returned."""
        (tmp_path / "doc.pdf").write_text("x")
        (tmp_path / "doc.txt").write_text("x")

        pdfs, _ = _collect_document_paths([str(tmp_path)])
        pdf_names = {Path(p).name for p in pdfs}
        assert "doc.pdf" in pdf_names
        assert "doc.txt" not in pdf_names

    def test_returns_sorted_paths(self, tmp_path):
        """Paths should be returned in sorted order."""
        (tmp_path / "b.pdf").write_text("x")
        (tmp_path / "a.pdf").write_text("x")

        pdfs, _ = _collect_document_paths([str(tmp_path)])
        assert pdfs == sorted(pdfs)

    def test_rejects_non_pdf_files(self, tmp_path):
        """Non-PDF files should be skipped."""
        (tmp_path / "readme.txt").write_text("x")
        (tmp_path / "doc.pdf").write_text("x")

        pdfs, _ = _collect_document_paths([str(tmp_path)])
        assert len(pdfs) == 1

    def test_expands_directory_recursively(self, tmp_path):
        """Should find PDFs in subdirectories."""
        subdir = tmp_path / "sub"
        subdir.mkdir()
        (subdir / "nested.pdf").write_text("x")
        (tmp_path / "root.pdf").write_text("x")

        pdfs, _ = _collect_document_paths([str(tmp_path)])
        pdf_names = {Path(p).name for p in pdfs}
        assert "root.pdf" in pdf_names
        assert "nested.pdf" in pdf_names

    def test_handles_file_paths_directly(self, tmp_path):
        """Direct file paths should be resolved."""
        pdf_file = tmp_path / "direct.pdf"
        pdf_file.write_text("x")

        pdfs, _ = _collect_document_paths([str(pdf_file)])
        assert len(pdfs) == 1
        assert Path(pdfs[0]).name == "direct.pdf"

    def test_handles_empty_list(self):
        """Empty input should return empty list."""
        pdfs, _ = _collect_document_paths([])
        assert pdfs == []

    def test_no_duplicate_paths(self, tmp_path):
        """Duplicates should be removed."""
        (tmp_path / "a.pdf").write_text("x")
        pdf = str(tmp_path / "a.pdf")
        pdfs, _ = _collect_document_paths([pdf, pdf])
        assert len(pdfs) == 1

    def test_ignores_non_pdf_files_in_directory(self, tmp_path):
        """Non-PDF files in directory should be ignored."""
        (tmp_path / "readme.md").write_text("x")
        (tmp_path / "notes.docx").write_text("x")

        pdfs, _ = _collect_document_paths([str(tmp_path)])
        assert pdfs == []

    def test_mixed_inputs_sorted(self, tmp_path):
        """Mix of files, directories, and globs should be sorted."""
        (tmp_path / "alpha.pdf").write_text("x")
        alpha_path = str(tmp_path / "alpha.pdf")
        (tmp_path / "beta.pdf").write_text("x")
        beta_path = str(tmp_path / "beta.pdf")

        pdfs, _ = _collect_document_paths([beta_path, alpha_path])
        assert pdfs == sorted(pdfs)

    def test_expands_glob_pattern(self, tmp_path, monkeypatch):
        """Glob patterns like '*.pdf' should expand to matching files."""
        (tmp_path / "a.pdf").write_text("x")
        (tmp_path / "b.pdf").write_text("x")
        (tmp_path / "c.txt").write_text("x")
        monkeypatch.chdir(tmp_path)

        pdfs, _ = _collect_document_paths(["*.pdf"])
        pdf_names = {Path(p).name for p in pdfs}
        assert pdf_names == {"a.pdf", "b.pdf"}

    def test_expands_relative_glob_with_dir_prefix(self, tmp_path, monkeypatch):
        """The config.yaml pattern './data/*.pdf' must find PDFs in data/."""
        data = tmp_path / "data"
        data.mkdir()
        (data / "doc1.pdf").write_text("x")
        (data / "doc2.pdf").write_text("x")
        (data / "notes.txt").write_text("x")
        monkeypatch.chdir(tmp_path)

        pdfs, _ = _collect_document_paths(["./data/*.pdf"])
        pdf_names = {Path(p).name for p in pdfs}
        assert pdf_names == {"doc1.pdf", "doc2.pdf"}

    def test_expands_recursive_glob(self, tmp_path, monkeypatch):
        """'**/*.pdf' should match PDFs at any depth."""
        sub = tmp_path / "sub"
        sub.mkdir()
        (tmp_path / "root.pdf").write_text("x")
        (sub / "nested.pdf").write_text("x")
        monkeypatch.chdir(tmp_path)

        pdfs, _ = _collect_document_paths(["**/*.pdf"])
        pdf_names = {Path(p).name for p in pdfs}
        assert pdf_names == {"root.pdf", "nested.pdf"}

    def test_glob_matching_nothing_returns_empty(self, tmp_path, monkeypatch):
        """A glob that matches no PDFs should return an empty list."""
        (tmp_path / "readme.txt").write_text("x")
        monkeypatch.chdir(tmp_path)

        paths, _ = _collect_document_paths(["*.pdf"])
        assert paths == []

    # ------------------------------------------------------------------
    # HTML entry handling (Task 7)
    # ------------------------------------------------------------------

    def test_html_folder_glob_collects_and_maps(self, tmp_path, monkeypatch):
        """``<folder>/*.html`` collects the folder's HTML files and maps
        each to the resolved folder (its source-set identity)."""
        site = tmp_path / "data" / "site_1"
        site.mkdir(parents=True)
        (site / "a.html").write_text("x")
        (site / "b.html").write_text("x")
        (site / "c.txt").write_text("x")
        monkeypatch.chdir(tmp_path)

        paths, html_roots = _collect_document_paths(["./data/site_1/*.html"])

        assert {Path(p).name for p in paths} == {"a.html", "b.html"}
        root = str(site.resolve())
        assert set(html_roots.values()) == {root}
        for p in paths:
            assert html_roots[p] == root

    def test_html_recursive_glob_maps_same_folder(self, tmp_path, monkeypatch):
        """``<folder>/**/*.html`` maps files at every depth to the same
        top-level folder."""
        site = tmp_path / "data" / "site_1"
        sub = site / "pages"
        sub.mkdir(parents=True)
        (site / "top.html").write_text("x")
        (sub / "nested.html").write_text("x")
        monkeypatch.chdir(tmp_path)

        paths, html_roots = _collect_document_paths(["./data/site_1/**/*.html"])

        assert {Path(p).name for p in paths} == {"top.html", "nested.html"}
        assert set(html_roots.values()) == {str(site.resolve())}

    def test_html_missing_folder_skipped_with_warning(
        self, tmp_path, monkeypatch, caplog
    ):
        """A nonexistent HTML folder is skipped with a warning."""
        monkeypatch.chdir(tmp_path)
        with caplog.at_level(logging.WARNING):
            paths, html_roots = _collect_document_paths(["./nope/*.html"])

        assert paths == []
        assert html_roots == {}
        assert any(
            "HTML folder not found" in r.getMessage()
            and "./nope/*.html" in r.getMessage()
            for r in caplog.records
        )

    def test_bare_html_file_maps_to_parent_folder(self, tmp_path):
        """A bare .html entry is collected; its set is the resolved parent
        folder (open question 1)."""
        site = tmp_path / "site_1"
        site.mkdir()
        page = site / "page.html"
        page.write_text("x")

        paths, html_roots = _collect_document_paths([str(page)])

        assert paths == [str(page.resolve())]
        assert html_roots == {str(page.resolve()): str(site.resolve())}

    def test_bare_file_and_folder_glob_share_one_set(self, tmp_path, monkeypatch):
        """A bare file inside the same folder as an HTML glob entry maps to
        the same resolved folder, so both forms join one source set."""
        site = tmp_path / "site_1"
        site.mkdir()
        (site / "a.html").write_text("x")
        (site / "b.html").write_text("x")
        monkeypatch.chdir(tmp_path)

        paths, html_roots = _collect_document_paths(
            [str(site / "a.html"), "./site_1/*.html"]
        )

        # a.html is de-duplicated: one entry in paths, one set root
        assert len(paths) == 2
        assert set(html_roots.values()) == {str(site.resolve())}
        assert html_roots[str((site / "a.html").resolve())] == str(site.resolve())

    def test_conflicting_roots_warn_and_last_entry_wins(self, tmp_path, monkeypatch, caplog):
        """The same file reached through a recursive glob (root ``data``)
        and a bare path (root ``data/site_1``) conflicts: the last entry
        wins, and a warning names both roots."""
        site = tmp_path / "data" / "site_1"
        site.mkdir(parents=True)
        (site / "a.html").write_text("x")
        monkeypatch.chdir(tmp_path)

        with caplog.at_level(logging.WARNING):
            paths, html_roots = _collect_document_paths(
                ["./data/**/*.html", str(site / "a.html")]
            )

        assert len(paths) == 1  # de-duplicated
        # Last entry (the bare path) wins the root assignment.
        assert html_roots[str((site / "a.html").resolve())] == str(site.resolve())
        assert any("two source roots" in r.getMessage() for r in caplog.records)

    def test_bare_html_missing_file_skipped_with_warning(self, tmp_path, caplog):
        """A bare .html entry whose file does not exist is skipped with a
        warning."""
        with caplog.at_level(logging.WARNING):
            paths, html_roots = _collect_document_paths([str(tmp_path / "nope.html")])

        assert paths == []
        assert html_roots == {}
        assert any("nope.html" in r.getMessage() for r in caplog.records)

    def test_glob_matching_no_pdfs_warns(self, tmp_path, monkeypatch, caplog):
        """A glob that matches files but no PDFs logs a typo warning
        naming the entry."""
        (tmp_path / "a.txt").write_text("x")
        monkeypatch.chdir(tmp_path)
        with caplog.at_level(logging.WARNING):
            paths, _ = _collect_document_paths(["*.txt"])

        assert paths == []
        assert any("*.txt" in r.getMessage() for r in caplog.records)

    def test_htm_glob_warns_not_collected(self, tmp_path, monkeypatch, caplog):
        """A ``*.htm``-shaped glob is not collected (open question 1) and
        logs an explanatory warning."""
        (tmp_path / "a.htm").write_text("x")
        monkeypatch.chdir(tmp_path)
        with caplog.at_level(logging.WARNING):
            paths, html_roots = _collect_document_paths(["*.htm"])

        assert paths == []
        assert html_roots == {}
        assert any("not collected" in r.getMessage() for r in caplog.records)

    def test_bare_htm_file_warns_not_collected(self, tmp_path, caplog):
        """A bare ``.htm`` file is not collected (open question 1) and
        logs an explanatory warning — consistent with the ``*.htm`` glob
        warning."""
        (tmp_path / "page.htm").write_text("x")
        with caplog.at_level(logging.WARNING):
            paths, html_roots = _collect_document_paths([str(tmp_path / "page.htm")])

        assert paths == []
        assert html_roots == {}
        assert any(
            "page.htm" in r.getMessage() and "not collected" in r.getMessage()
            for r in caplog.records
        )

    def test_generic_glob_still_collects_pdfs_only(self, tmp_path, monkeypatch):
        """A generic (non-HTML-shaped) glob keeps the PDF semantics: it
        collects the .pdf matches and nothing else."""
        data = tmp_path / "data"
        data.mkdir()
        (data / "a.pdf").write_text("x")
        (data / "b.html").write_text("x")
        monkeypatch.chdir(tmp_path)

        paths, html_roots = _collect_document_paths(["./data/*"])

        assert [Path(p).name for p in paths] == ["a.pdf"]
        assert html_roots == {}

    def test_directory_entry_collects_pdfs_only(self, tmp_path):
        """A directory entry keeps the PDF semantics: HTML files inside
        are not collected (only explicit ``<folder>/*.html`` entries are)."""
        site = tmp_path / "site"
        site.mkdir()
        (site / "a.pdf").write_text("x")
        (site / "b.html").write_text("x")

        paths, html_roots = _collect_document_paths([str(site)])

        assert [Path(p).name for p in paths] == ["a.pdf"]
        assert html_roots == {}

    def test_mixed_inputs_sorted_and_deduplicated(self, tmp_path, monkeypatch):
        """Mixed PDF + HTML entries are sorted and de-duplicated."""
        site = tmp_path / "s"
        site.mkdir()
        (site / "a.html").write_text("x")
        (site / "b.html").write_text("x")
        (tmp_path / "z.pdf").write_text("x")
        (tmp_path / "m.pdf").write_text("x")
        monkeypatch.chdir(tmp_path)

        paths, _ = _collect_document_paths(
            [str(site / "b.html"), "./s/*.html", "z.pdf", "m.pdf", str(site / "b.html")]
        )

        assert len(paths) == 4
        assert paths == sorted(paths)


# ------------------------------------------------------------------
# _resolve_document_paths tests
# ------------------------------------------------------------------


class TestResolveDocumentPaths:
    """Tests for _resolve_document_paths helper."""

    def test_cli_overrides_config(self):
        """CLI documents should override config."""
        from rag_system.config import Config

        config = Config(documents=["/config/path.pdf"])
        result = _resolve_document_paths(["/cli/path.pdf"], config)
        assert result == ["/cli/path.pdf"]

    def test_uses_config_when_no_cli(self):
        """Should use config when no CLI documents provided."""
        from rag_system.config import Config

        config = Config(documents=["/config/path1.pdf", "/config/path2.pdf"])
        result = _resolve_document_paths([], config)
        assert result == sorted(["/config/path1.pdf", "/config/path2.pdf"])

    def test_empty_both_returns_empty(self):
        """Empty config and no CLI should return empty list."""
        from rag_system.config import Config

        config = Config(documents=[])
        result = _resolve_document_paths([], config)
        assert result == []


# ------------------------------------------------------------------
# parse_args tests
# ------------------------------------------------------------------


class TestParseArgs:
    """Tests for CLI argument parsing."""

    def test_default_values(self):
        args = parse_args([])
        assert args.config is None
        assert args.documents is None
        assert args.verbose is False

    def test_config_path(self):
        args = parse_args(["--config", "/path/to/config.yaml"])
        assert args.config == "/path/to/config.yaml"

    def test_documents_override(self):
        args = parse_args(["--documents", "doc1.pdf", "doc2.pdf"])
        assert args.documents == ["doc1.pdf", "doc2.pdf"]

    def test_verbose_flag(self):
        args = parse_args(["-v"])
        assert args.verbose is True

    def test_all_options(self):
        args = parse_args(
            [
                "--config",
                "/custom.yaml",
                "--documents",
                "file1.pdf",
                "file2.pdf",
                "-v",
            ]
        )
        assert args.config == "/custom.yaml"
        assert args.documents == ["file1.pdf", "file2.pdf"]
        assert args.verbose is True

    def test_help(self, capsys):
        """--help should print usage and exit."""
        with pytest.raises(SystemExit):
            parse_args(["--help"])
        captured = capsys.readouterr()
        assert "RAG Chunking Pipeline" in captured.out


# ------------------------------------------------------------------
# _print_summary tests
# ------------------------------------------------------------------


class TestPrintSummary:
    """Tests for summary printing."""

    def test_summary_prints_all_fields(self, capsys):
        summary = {
            "documents_processed": 2,
            "total_pages": 10,
            "total_chunks": 50,
            "vectors_stored": 50,
            "errors": [],
        }
        _print_summary(summary)
        captured = capsys.readouterr()
        assert "2" in captured.out
        assert "10" in captured.out
        assert "50" in captured.out

    def test_summary_shows_no_errors(self, capsys):
        summary = {
            "documents_processed": 1,
            "total_pages": 5,
            "total_chunks": 20,
            "vectors_stored": 20,
            "errors": [],
        }
        _print_summary(summary)
        captured = capsys.readouterr()
        assert "None" in captured.out

    def test_summary_shows_errors(self, capsys):
        summary = {
            "documents_processed": 1,
            "total_pages": 5,
            "total_chunks": 20,
            "vectors_stored": 20,
            "errors": [
                {"file": "/bad/doc.pdf", "error": "PDF not found"},
            ],
        }
        _print_summary(summary)
        captured = capsys.readouterr()
        assert "/bad/doc.pdf" in captured.out
        assert "PDF not found" in captured.out

    def test_summary_zero_values(self, capsys):
        summary = {
            "documents_processed": 0,
            "total_pages": 0,
            "total_chunks": 0,
            "vectors_stored": 0,
            "errors": [],
        }
        _print_summary(summary)
        captured = capsys.readouterr()
        assert "Documents processed : 0" in captured.out


# ------------------------------------------------------------------
# _group_html_sets tests (plan Task 8)
# ------------------------------------------------------------------


class TestGroupHtmlSets:
    """Tests for the _group_html_sets helper."""

    def test_same_folder_files_form_one_set(self):
        paths = ["/data/site_1/a.html", "/data/site_1/b.html"]
        roots = {
            "/data/site_1/a.html": "/data/site_1",
            "/data/site_1/b.html": "/data/site_1",
        }
        sets = _group_html_sets(paths, roots)
        assert [s.root for s in sets] == ["/data/site_1"]
        assert sets[0].files == ["/data/site_1/a.html", "/data/site_1/b.html"]

    def test_distinct_folders_form_distinct_sets(self):
        paths = ["/data/site_1/a.html", "/data/site_2/b.html"]
        roots = {
            "/data/site_1/a.html": "/data/site_1",
            "/data/site_2/b.html": "/data/site_2",
        }
        sets = _group_html_sets(paths, roots)
        assert [s.root for s in sets] == ["/data/site_1", "/data/site_2"]
        assert sets[0].files == ["/data/site_1/a.html"]
        assert sets[1].files == ["/data/site_2/b.html"]

    def test_set_order_follows_sorted_path_list(self):
        paths = ["/data/a/x.html", "/data/b/y.html", "/data/a/z.html"]
        roots = {
            "/data/a/x.html": "/data/a",
            "/data/b/y.html": "/data/b",
            "/data/a/z.html": "/data/a",
        }
        sets = _group_html_sets(paths, roots)
        assert [s.root for s in sets] == ["/data/a", "/data/b"]
        assert sets[0].files == ["/data/a/x.html", "/data/a/z.html"]

    def test_no_html_files_no_sets(self):
        assert _group_html_sets(["/data/doc.pdf"], {}) == []


# ------------------------------------------------------------------
# run_pipeline tests (mocked components)
# ------------------------------------------------------------------


class TestRunPipeline:
    """Tests for run_pipeline with mocked components."""

    def _make_config(self, **overrides):
        """Create a Config with sensible defaults."""
        from rag_system.config import Config

        defaults = {
            "documents": [],
            "embedding": {"api_url": "http://localhost:9931/v1"},
            "qdrant": {
                "storage_path": "./.test_qdrant_data",
                "collection_name": "test_chunks",
                "vector_size": 768,
                "distance": "Cosine",
            },
        }
        defaults.update(overrides)
        return Config(**defaults)

    def _make_page(self, path, text="test", headings=None, page_number=1):
        """Create a PageChunk mock."""
        from rag_system.ingest.chunking.models import PageChunk

        return PageChunk(
            file_path=path,
            page_number=page_number,
            text=text,
            headings=headings or [],
        )

    def _make_chunk(
        self,
        path,
        text="chunk text",
        chunk_index=0,
        dense=None,
        sparse=None,
        source_root="",
    ):
        """Create a Chunk with vectors."""
        from rag_system.ingest.chunking.models import Chunk

        if dense is None:
            dense = [0.1] * 768
        if sparse is None:
            sparse = {"word": 0.5}
        return Chunk(
            id=f"chunk-{chunk_index}",
            text=text,
            file_path=path,
            page_number=1,
            chunk_index=chunk_index,
            dense_vector=dense,
            sparse_vector=sparse,
            source_root=source_root,
        )

    def _make_embed_result(self, n=1, dim=768):
        """Create a mock EmbeddingResult."""
        result = MagicMock()
        result.count = n
        result.dense_vectors = [[0.1] * dim] * n
        result.sparse_vectors = [{"word": 0.5}] * n
        return result

    def _run_pipeline_with_mocks(self, config, **mocks):
        """Run run_pipeline with all component mocks.

        Parameters
        ----------
        config : Config
            Pipeline configuration.
        mocks : dict
            Override mock return values. Keys:
            - extract_return: value returned by extract_text per file
            - extract_side_effect: callable for extract_text side_effect
            - html_extract_return: value returned by the HTML processor's
              extract_text per file
            - html_extract_side_effect: callable for HTML extract side_effect
            - split_return: value returned by split per file
            - split_side_effect: callable for split side_effect
            - embed_return: MagicMock for embed_texts return
            - embed_side_effect: callable for embed_texts side_effect
            - upsert_count: int for QdrantStore.upsert_chunks result.upserted
        """
        import rag_system.ingest.pipeline as main_module

        extract_return = mocks.get("extract_return")
        extract_side_effect = mocks.get("extract_side_effect")
        html_extract_return = mocks.get("html_extract_return")
        html_extract_side_effect = mocks.get("html_extract_side_effect")
        split_return = mocks.get("split_return")
        split_side_effect = mocks.get("split_side_effect")
        embed_result = mocks.get("embed_result", self._make_embed_result())
        upsert_count = mocks.get("upsert_count", 0)
        embed_side_effect = mocks.get("embed_side_effect")

        with (
            patch.object(main_module, "PDFProcessor") as mock_proc_cls,
            patch.object(main_module, "HTMLProcessor") as mock_html_cls,
            patch.object(main_module, "TextSplitter") as mock_split_cls,
            patch.object(main_module, "Embedder") as mock_emb_cls,
            patch.object(main_module, "QdrantStore") as mock_store_cls,
        ):
            # Processor mock
            proc_mock = MagicMock()
            if extract_side_effect:
                proc_mock.extract_text.side_effect = extract_side_effect
            elif extract_return is not None:
                proc_mock.extract_text.return_value = extract_return
            mock_proc_cls.return_value = proc_mock

            # HTML processor mock (called only for .html documents)
            html_proc_mock = MagicMock()
            if html_extract_side_effect:
                html_proc_mock.extract_text.side_effect = html_extract_side_effect
            elif html_extract_return is not None:
                html_proc_mock.extract_text.return_value = html_extract_return
            mock_html_cls.return_value = html_proc_mock

            # Splitter mock
            split_mock = MagicMock()
            if split_side_effect:
                split_mock.split.side_effect = split_side_effect
            elif split_return is not None:
                split_mock.split.return_value = split_return
            mock_split_cls.return_value = split_mock

            # Embedder mock
            emb_mock = MagicMock()
            if embed_side_effect:
                emb_mock.embed_texts.side_effect = embed_side_effect
            else:
                emb_mock.embed_texts.return_value = embed_result
            mock_emb_cls.return_value = emb_mock

            # Store mock
            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=upsert_count, skipped=[], total=upsert_count
            )
            # Deletion mocks return 0: a bare MagicMock return value
            # would be truthy and logged via ``%d``, raising a logging
            # error on every deletion.
            store_mock.delete_chunks_by_file_path.return_value = 0
            store_mock.delete_chunks_by_source_root.return_value = 0
            mock_store_cls.return_value = store_mock

            return main_module.run_pipeline(config)

    def test_no_pdfs_found(self, tmp_path):
        """Empty directory should return zero counts."""
        config = self._make_config(documents=[str(tmp_path)])
        summary = self._run_pipeline_with_mocks(config)
        assert summary["documents_processed"] == 0
        assert summary["total_pages"] == 0
        assert summary["total_chunks"] == 0
        assert summary["vectors_stored"] == 0

    def test_successful_processing(self):
        """Full pipeline should process all files."""
        config = self._make_config(documents=["/test/doc1.pdf", "/test/doc2.pdf"])

        pages1 = [self._make_page("/test/doc1.pdf")]
        pages2 = [self._make_page("/test/doc2.pdf")]
        chunks1 = [self._make_chunk("/test/doc1.pdf")]
        chunks2 = [self._make_chunk("/test/doc2.pdf")]  # noqa: F841

        def extract_text(path):
            if path == "/test/doc1.pdf":
                return pages1
            return pages2

        # Each file has 1 chunk; upsert is called per-file, so each returns upsert_count=1
        summary = self._run_pipeline_with_mocks(
            config,
            extract_side_effect=extract_text,
            split_return=chunks1,  # First call returns chunks1
            embed_result=self._make_embed_result(n=2),
            upsert_count=1,
        )

        assert summary["documents_processed"] == 2
        assert summary["total_pages"] == 2
        assert summary["total_chunks"] == 2
        assert summary["vectors_stored"] == 2
        assert summary["errors"] == []

    def test_file_not_found_error_handled(self):
        """Missing PDF should be logged, not crash."""
        config = self._make_config(documents=["/nonexistent.pdf"])

        def extract_text(path):
            raise FileNotFoundError("PDF not found")

        summary = self._run_pipeline_with_mocks(
            config,
            extract_side_effect=extract_text,
        )

        assert summary["documents_processed"] == 0
        assert summary["total_chunks"] == 0
        assert len(summary["errors"]) == 1
        assert summary["errors"][0]["file"] == "/nonexistent.pdf"
        assert "not found" in summary["errors"][0]["error"]

    def test_embedding_failure_handled(self):
        """Embedding failure should be logged, not crash."""
        config = self._make_config(documents=["/test/doc.pdf"])
        pages = [self._make_page("/test/doc.pdf")]
        chunks = [self._make_chunk("/test/doc.pdf")]

        def embed_texts(texts, **kwargs):
            raise RuntimeError("API timeout")

        summary = self._run_pipeline_with_mocks(
            config,
            extract_return=pages,
            split_return=chunks,
            embed_side_effect=embed_texts,
        )

        # Document was processed and chunks created, but embedding failed so none stored
        assert summary["documents_processed"] == 1
        assert summary["total_chunks"] == 1
        assert summary["vectors_stored"] == 0
        assert len(summary["errors"]) == 1
        assert "API timeout" in summary["errors"][0]["error"]

    def test_split_failure_handled(self):
        """Splitting failure should be logged, not crash."""
        config = self._make_config(documents=["/test/doc.pdf"])
        pages = [self._make_page("/test/doc.pdf")]

        def split(pages_arg):
            raise ValueError("Invalid strategy")

        summary = self._run_pipeline_with_mocks(
            config,
            extract_return=pages,
            split_side_effect=split,
        )

        # Document was processed, but splitting failed
        assert summary["documents_processed"] == 1
        assert summary["total_chunks"] == 0
        assert len(summary["errors"]) == 1
        assert "Invalid strategy" in summary["errors"][0]["error"]

    def test_mixed_success_and_failure(self):
        """One file failing should not stop processing others."""
        config = self._make_config(documents=["/test/good.pdf", "/test/bad.pdf"])

        def extract_text(path):
            if path == "/test/bad.pdf":
                raise FileNotFoundError("missing")
            return [self._make_page("/test/good.pdf")]

        summary = self._run_pipeline_with_mocks(
            config,
            extract_side_effect=extract_text,
            split_return=[self._make_chunk("/test/good.pdf")],
            embed_result=self._make_embed_result(n=1),
            upsert_count=1,
        )

        assert summary["documents_processed"] == 1
        assert summary["total_chunks"] == 1
        assert summary["vectors_stored"] == 1
        assert len(summary["errors"]) == 1
        assert "/test/bad.pdf" in summary["errors"][0]["file"]

    def test_html_document_end_to_end(self, tmp_path):
        """An HTML document flows through the same pipeline stages as a
        PDF; each HTML document counts as exactly one page."""
        page = (tmp_path / "page.html").resolve()
        page.write_text("<html><body>hi</body></html>")
        config = self._make_config(documents=[str(page)])
        pages = [self._make_page(str(page), text="# Heading")]
        chunks = [self._make_chunk(str(page))]

        summary = self._run_pipeline_with_mocks(
            config,
            html_extract_return=pages,
            split_return=chunks,
            embed_result=self._make_embed_result(),
            upsert_count=1,
        )

        assert summary["documents_processed"] == 1
        assert summary["total_pages"] == 1
        assert summary["total_chunks"] == 1
        assert summary["vectors_stored"] == 1
        assert summary["errors"] == []

    def test_mixed_run_dispatches_each_file_to_its_processor(self, tmp_path):
        """A mixed run must call the PDF processor only for .pdf files
        and the HTML processor only for .html files."""
        pdf_file = (tmp_path / "a.pdf").resolve()
        pdf_file.write_bytes(b"%PDF-1.4")
        site = tmp_path / "site"
        site.mkdir()
        html_file = (site / "b.html").resolve()
        html_file.write_text("<html><body>hi</body></html>")
        config = self._make_config(
            documents=[str(pdf_file), str(html_file)],
        )

        def pdf_extract(path):
            return [self._make_page(path)]

        def html_extract(path):
            return [self._make_page(path, text="# Heading")]

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_pdf_cls,
            patch("rag_system.ingest.pipeline.HTMLProcessor") as mock_html_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            pdf_proc = MagicMock()
            pdf_proc.extract_text.side_effect = pdf_extract
            mock_pdf_cls.return_value = pdf_proc

            html_proc = MagicMock()
            html_proc.extract_text.side_effect = html_extract
            mock_html_cls.return_value = html_proc

            split_mock = MagicMock()
            split_mock.split.return_value = [self._make_chunk("/test/x")]
            mock_split_cls.return_value = split_mock

            emb_mock = MagicMock()
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)
            mock_emb_cls.return_value = emb_mock

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.return_value = 0
            store_mock.delete_chunks_by_source_root.return_value = 0
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=1, skipped=[], total=1
            )
            mock_store_cls.return_value = store_mock

            summary = run_pipeline(config)

        assert [c.args[0] for c in pdf_proc.extract_text.call_args_list] == [
            str(pdf_file)
        ]
        assert [c.args[0] for c in html_proc.extract_text.call_args_list] == [
            str(html_file)
        ]
        assert summary["documents_processed"] == 2
        assert summary["vectors_stored"] == 2
        assert summary["errors"] == []

    def test_html_extraction_failure_recorded_and_run_continues(self, tmp_path):
        """A failing HTML document must be recorded as an error without
        stopping the run."""
        bad = (tmp_path / "bad.html").resolve()
        bad.write_text("<html><body>hi</body></html>")
        good = (tmp_path / "good.html").resolve()
        good.write_text("<html><body>hi</body></html>")
        config = self._make_config(
            documents=[str(bad), str(good)],
        )

        def html_extract(path):
            if "bad" in path:
                raise ValueError("parse failure")
            return [self._make_page(path)]

        summary = self._run_pipeline_with_mocks(
            config,
            html_extract_side_effect=html_extract,
            split_return=[self._make_chunk("/test/good.html")],
            embed_result=self._make_embed_result(n=1),
            upsert_count=1,
        )

        assert len(summary["errors"]) == 1
        assert summary["errors"][0]["file"] == str(bad)
        assert "parse failure" in summary["errors"][0]["error"]
        assert summary["documents_processed"] == 1
        assert summary["vectors_stored"] == 1

    # ------------------------------------------------------------------
    # HTML source sets: source_root + set-based deletion (Task 8)
    # ------------------------------------------------------------------

    def test_html_set_deletes_each_file_then_sweeps_orphans(self, tmp_path):
        """A set of two HTML files deletes each file's stale chunks by
        file path (the per-file safety invariant), upserts, and then
        sweeps the set's orphans once — with the resolved set folder and
        the set's own files excluded; every upserted chunk carries the
        folder as its source_root."""
        site = tmp_path / "site_1"
        site.mkdir()
        page_a = site / "a.html"
        page_a.write_text("<html><body>a</body></html>")
        page_b = site / "b.html"
        page_b.write_text("<html><body>b</body></html>")
        root = str(site.resolve())
        config = self._make_config(documents=[str(page_a), str(page_b)])

        events: list[str] = []
        upserted_chunks: list = []

        def html_extract(path):
            return [self._make_page(path, text="body text")]

        def split_side_effect(pages):
            # Emulate the real splitter propagating source_root from
            # pages onto chunks.
            return [
                self._make_chunk(p.file_path, source_root=p.source_root)
                for p in pages
            ]

        def upsert_side_effect(chunks, **kwargs):
            events.append("upsert")
            upserted_chunks.extend(chunks)
            return UpsertResult(upserted=len(chunks), skipped=[], total=len(chunks))

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor"),
            patch("rag_system.ingest.pipeline.HTMLProcessor") as mock_html_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            html_proc = mock_html_cls.return_value
            html_proc.extract_text.side_effect = html_extract
            mock_split_cls.return_value.split.side_effect = split_side_effect
            emb_mock = mock_emb_cls.return_value
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)

            store_mock = mock_store_cls.return_value
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.side_effect = (
                lambda fp: (events.append(f"delete_file:{fp}"), 0)[1]
            )
            store_mock.delete_chunks_by_source_root.side_effect = (
                lambda r, exclude_file_paths=None: (
                    events.append(f"delete:{r}"), 3
                )[1]
            )
            store_mock.upsert_chunks.side_effect = upsert_side_effect

            summary = run_pipeline(config)

        assert summary["errors"] == []
        assert summary["vectors_stored"] == 2
        a = str(page_a.resolve())
        b = str(page_b.resolve())
        # Per-file stale deletion before each upsert; one orphan sweep
        # per set, after the set's last upsert.
        assert events == [
            f"delete_file:{a}",
            "upsert",
            f"delete_file:{b}",
            "upsert",
            f"delete:{root}",
        ]
        # The sweep matches the set root but excludes the set's own
        # files (renamed/removed files' chunks are what it removes).
        store_mock.delete_chunks_by_source_root.assert_called_once_with(
            root, exclude_file_paths=[a, b]
        )
        # Both upserted chunks carry the set identity.
        assert [c.source_root for c in upserted_chunks] == [root, root]

    def test_pdf_and_html_units_use_their_own_deletion(self, tmp_path):
        """In a mixed run, both files are deleted per file by file path
        (the per-file safety invariant); the HTML set is additionally
        swept by source_root (orphan cleanup) with its own file
        excluded — never with the "" root PDFs store (the Decision 7
        empty-string guard)."""
        pdf = tmp_path / "doc.pdf"
        pdf.write_bytes(b"%PDF-1.4")
        site = tmp_path / "site_1"
        site.mkdir()
        page = site / "a.html"
        page.write_text("<html><body>a</body></html>")
        root = str(site.resolve())
        config = self._make_config(documents=[str(pdf), str(page)])

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.HTMLProcessor") as mock_html_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            proc_mock = mock_proc_cls.return_value
            proc_mock.extract_text.side_effect = lambda p: [self._make_page(p)]
            html_proc = mock_html_cls.return_value
            html_proc.extract_text.side_effect = lambda p: [self._make_page(p)]
            mock_split_cls.return_value.split.return_value = [self._make_chunk("/x")]
            emb_mock = mock_emb_cls.return_value
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)

            store_mock = mock_store_cls.return_value
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.return_value = 0
            store_mock.delete_chunks_by_source_root.return_value = 0
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=1, skipped=[], total=1
            )

            run_pipeline(config)

        # Both files are deleted per file by file path (PDF first: the
        # document list is sorted).
        file_paths = [
            c.args[0] for c in store_mock.delete_chunks_by_file_path.call_args_list
        ]
        assert file_paths == [str(pdf.resolve()), str(page.resolve())]
        # The HTML set's orphan sweep runs once, by source root, and
        # excludes the set's own file — never the "" root PDFs store.
        roots = [c.args[0] for c in store_mock.delete_chunks_by_source_root.call_args_list]
        assert roots == [root]
        assert "" not in roots
        assert store_mock.delete_chunks_by_source_root.call_args.kwargs[
            "exclude_file_paths"
        ] == [str(page.resolve())]

    def test_failing_html_file_keeps_its_chunks(self, tmp_path):
        """A file that fails extraction is never per-file deleted, and
        the set's orphan sweep excludes it — its existing chunks are
        kept (the safety invariant: per-file blast radius only)."""
        page = tmp_path / "page.html"
        page.write_text("<html><body>x</body></html>")
        root = str(page.resolve().parent)
        config = self._make_config(documents=[str(page)])

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor"),
            patch("rag_system.ingest.pipeline.HTMLProcessor") as mock_html_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            html_proc = mock_html_cls.return_value
            html_proc.extract_text.side_effect = FileNotFoundError("gone")
            mock_split_cls.return_value.split.return_value = [self._make_chunk("/x")]
            emb_mock = mock_emb_cls.return_value
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)

            store_mock = mock_store_cls.return_value
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_source_root.return_value = 5
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=1, skipped=[], total=1
            )

            summary = run_pipeline(config)

        store_mock.delete_chunks_by_file_path.assert_not_called()
        # The orphan sweep runs but excludes the failed file: only
        # chunks of files no longer in the set (renamed/removed) are
        # swept, the failed file's old chunks survive.
        store_mock.delete_chunks_by_source_root.assert_called_once_with(
            root, exclude_file_paths=[str(page.resolve())]
        )
        store_mock.upsert_chunks.assert_not_called()
        assert len(summary["errors"]) == 1
        assert summary["errors"][0]["file"] == str(page.resolve())

    def test_partial_html_set_run_continues_and_orphans_swept(self, tmp_path):
        """Within a set, a failing file keeps its old chunks (no
        per-file deletion for it); the good file is deleted per file
        before its upsert; each set's orphans are swept exactly once,
        after the set's files and with the set's own files excluded; and
        the run continues to the next set."""
        site1 = tmp_path / "s1"
        site1.mkdir()
        bad = site1 / "bad.html"
        bad.write_text("x")
        good = site1 / "good.html"
        good.write_text("x")
        site2 = tmp_path / "s2"
        site2.mkdir()
        other = site2 / "c.html"
        other.write_text("x")
        root1 = str(site1.resolve())
        root2 = str(site2.resolve())
        config = self._make_config(
            documents=[str(bad), str(good), str(other)]
        )

        events: list[str] = []

        def html_extract(path):
            if "bad" in Path(path).name:
                raise ValueError("decode failed")
            return [self._make_page(path)]

        def split_side_effect(pages):
            return [
                self._make_chunk(p.file_path, source_root=p.source_root)
                for p in pages
            ]

        def upsert_side_effect(chunks, **kwargs):
            events.append("upsert")
            return UpsertResult(upserted=len(chunks), skipped=[], total=len(chunks))

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor"),
            patch("rag_system.ingest.pipeline.HTMLProcessor") as mock_html_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            html_proc = mock_html_cls.return_value
            html_proc.extract_text.side_effect = html_extract
            mock_split_cls.return_value.split.side_effect = split_side_effect
            emb_mock = mock_emb_cls.return_value
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)

            store_mock = mock_store_cls.return_value
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.side_effect = (
                lambda fp: (events.append(f"delete_file:{fp}"), 0)[1]
            )
            store_mock.delete_chunks_by_source_root.side_effect = (
                lambda r, exclude_file_paths=None: (
                    events.append(f"delete:{r}"), 0
                )[1]
            )
            store_mock.upsert_chunks.side_effect = upsert_side_effect

            summary = run_pipeline(config)

        bad_path = str(bad.resolve())
        good_path = str(good.resolve())
        other_path = str(other.resolve())
        # The bad file fails before any deletion of its own; the good
        # file is deleted per file; each set's orphans are swept exactly
        # once, after the set's files.
        assert events == [
            f"delete_file:{good_path}",
            "upsert",
            f"delete:{root1}",
            f"delete_file:{other_path}",
            "upsert",
            f"delete:{root2}",
        ]
        sweeps = store_mock.delete_chunks_by_source_root.call_args_list
        assert [c.args[0] for c in sweeps] == [root1, root2]
        # Each sweep excludes its set's own files (the bad file among
        # them — its old chunks are kept).
        assert sweeps[0].kwargs["exclude_file_paths"] == sorted(
            [bad_path, good_path]
        )
        assert sweeps[1].kwargs["exclude_file_paths"] == [other_path]
        assert len(summary["errors"]) == 1
        assert summary["errors"][0]["file"] == bad_path
        assert summary["documents_processed"] == 2

    def test_empty_chunks_skipped(self):
        """Pages that produce no chunks should be skipped."""
        config = self._make_config(documents=["/test/empty.pdf"])
        pages = [self._make_page("/test/empty.pdf", text="")]

        summary = self._run_pipeline_with_mocks(
            config,
            extract_return=pages,
            split_return=[],  # No chunks produced
        )

        # Document was processed but no chunks produced
        assert summary["documents_processed"] == 1
        assert summary["total_pages"] == 1
        assert summary["total_chunks"] == 0
        assert summary["vectors_stored"] == 0

    def test_partial_failure_preserves_earlier_files(self):
        """If a middle file's upsert fails, earlier and later files still processed.

        This tests the core fix for pipeline partial failure handling:
        upsert happens per-file so that an upsert failure for file N
        preserves files 1..N-1 and allows files N+1..end to continue.
        """
        config = self._make_config(
            documents=[
                "/test/good1.pdf",
                "/test/good2.pdf",
                "/test/fail.pdf",
                "/test/good3.pdf",
            ],
        )

        pages_good = [self._make_page("/test/good1.pdf")]
        pages_fail = [self._make_page("/test/fail.pdf")]
        chunks_good = [self._make_chunk("/test/good1.pdf")]

        def extract_text(path):
            if path == "/test/fail.pdf":
                return pages_fail
            return pages_good

        # upsert_chunks fails on the third call (for /test/fail.pdf)
        upsert_calls: list[int] = []

        def upsert_side_effect(chunks, **kwargs):
            upsert_calls.append(len(chunks))
            if len(upsert_calls) == 3:
                raise RuntimeError("Qdrant connection lost")
            return UpsertResult(upserted=len(chunks), skipped=[], total=len(chunks))

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            # Processor
            proc_mock = MagicMock()
            proc_mock.extract_text.side_effect = extract_text
            mock_proc_cls.return_value = proc_mock

            # Splitter
            split_mock = MagicMock()
            split_mock.split.return_value = chunks_good
            mock_split_cls.return_value = split_mock

            # Embedder
            emb_mock = MagicMock()
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)
            mock_emb_cls.return_value = emb_mock

            # Store
            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.upsert_chunks.side_effect = upsert_side_effect
            mock_store_cls.return_value = store_mock

            from rag_system.ingest.pipeline import run_pipeline

            # Pipeline should continue despite the third file's upsert failure
            summary = run_pipeline(config)

        # Files are sorted alphabetically: fail, good1, good2, good3
        # So upsert call order is: fail(1), good1(2), good2(3), good3(4)
        # The 3rd call (good2) raises, but pipeline continues
        # Verify: all 4 files were processed
        assert summary["documents_processed"] == 4
        # Verify: 3 files successfully stored (good2's upsert was caught)
        assert summary["vectors_stored"] == 3
        # Verify: 1 error recorded for the failed upsert
        assert len(summary["errors"]) == 1
        assert "/test/good2.pdf" in summary["errors"][0]["file"]
        # Verify: upsert was attempted 4 times (all files, including the failed one)
        assert len(upsert_calls) == 4
        assert upsert_calls[0] == 1  # fail.pdf stored
        assert upsert_calls[1] == 1  # good1.pdf stored
        # The 3rd call (good2) raised but was caught
        assert upsert_calls[3] == 1  # good3.pdf stored

    def test_qdrant_collection_created(self):
        """Pipeline should call create_or_load_collection."""
        config = self._make_config(documents=["/test/doc.pdf"])
        pages = [self._make_page("/test/doc.pdf")]
        chunks = [self._make_chunk("/test/doc.pdf")]

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            proc_mock = MagicMock()
            proc_mock.extract_text.return_value = pages
            mock_proc_cls.return_value = proc_mock

            split_mock = MagicMock()
            split_mock.split.return_value = chunks
            mock_split_cls.return_value = split_mock

            emb_mock = MagicMock()
            emb_mock.embed_texts.return_value = self._make_embed_result()
            mock_emb_cls.return_value = emb_mock

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=1, skipped=[], total=1
            )
            mock_store_cls.return_value = store_mock

            # Import and call run_pipeline directly to use the mocks above
            from rag_system.ingest.pipeline import run_pipeline

            summary = run_pipeline(config)

        mock_store_cls.assert_called_once()
        store_mock.create_or_load_collection.assert_called_once()
        assert summary["vectors_stored"] == 1

    # ------------------------------------------------------------------
    # Chunking config wiring
    # ------------------------------------------------------------------

    def test_chunking_config_flows_into_splitter(self):
        """Non-default config.chunking values must reach TextSplitter."""
        from rag_system.ingest.chunking.text_splitter import SplitterConfig

        config = self._make_config(
            documents=["/test/doc.pdf"],
            chunking={
                "strategy": "sentence",
                "chunk_size": 300,
                "overlap": 40,
                "max_chunk_size": 800,
            },
        )
        pages = [self._make_page("/test/doc.pdf")]
        chunks = [self._make_chunk("/test/doc.pdf")]

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            proc_mock = MagicMock()
            proc_mock.extract_text.return_value = pages
            mock_proc_cls.return_value = proc_mock

            split_mock = MagicMock()
            split_mock.split.return_value = chunks
            mock_split_cls.return_value = split_mock

            emb_mock = MagicMock()
            emb_mock.embed_texts.return_value = self._make_embed_result()
            mock_emb_cls.return_value = emb_mock

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=1, skipped=[], total=1
            )
            mock_store_cls.return_value = store_mock

            from rag_system.ingest.pipeline import run_pipeline

            run_pipeline(config)

        assert mock_split_cls.call_count == 1
        (splitter_cfg,) = mock_split_cls.call_args.args
        assert isinstance(splitter_cfg, SplitterConfig)
        assert splitter_cfg.strategy == "sentence"
        assert splitter_cfg.chunk_size == 300
        assert splitter_cfg.overlap == 40
        assert splitter_cfg.max_chunk_size == 800

    def test_pipeline_honors_configured_strategy(self):
        """The pipeline must actually use the strategy from config.chunking.

        Uses the real TextSplitter (only processor/embedder/store are mocked)
        with text where ``sentence`` and ``fixed_size`` produce clearly
        different chunk boundaries, and asserts the observed chunks match
        the configured strategy.
        """
        long_word = "Antidisestablishmentarianism"
        first = (" ".join([long_word] * 17) + " " + "x" * 30).rstrip()
        filler = [
            "This second sentence is a bit longer than the first one.",
            "A third sentence goes on to provide even more context here.",
            "And a final sentence wraps up the whole paragraph neatly.",
            "One more short sentence to pad the length of the text out.",
        ]
        sentences = [first] + filler * 4
        text = " ".join(sentences)

        def run_with_strategy(strategy: str) -> list[str]:
            """Run the pipeline with the real splitter; return chunk texts."""
            config = self._make_config(
                documents=["/test/doc.pdf"],
                chunking={
                    "strategy": strategy,
                    "chunk_size": 500,
                    "overlap": 0,
                    "max_chunk_size": 1000,
                },
            )
            page = self._make_page("/test/doc.pdf", text=text, headings=[])
            captured: dict[str, list[str]] = {}

            def embed_texts(texts, **kwargs):
                captured["texts"] = list(texts)
                result = MagicMock()
                result.count = len(texts)
                result.dense_vectors = [[0.1] * 768] * len(texts)
                result.sparse_vectors = [{"word": 0.5}] * len(texts)
                return result

            with (
                patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
                patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
                patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
            ):
                proc_mock = MagicMock()
                proc_mock.extract_text.return_value = [page]
                mock_proc_cls.return_value = proc_mock

                emb_mock = MagicMock()
                emb_mock.embed_texts.side_effect = embed_texts
                mock_emb_cls.return_value = emb_mock

                store_mock = MagicMock()
                store_mock.create_or_load_collection.return_value = None
                store_mock.upsert_chunks.side_effect = lambda chunks, **kwargs: UpsertResult(
                    upserted=len(chunks), skipped=[], total=len(chunks)
                )
                mock_store_cls.return_value = store_mock

                from rag_system.ingest.pipeline import run_pipeline

                run_pipeline(config)

            assert "texts" in captured, "embed_texts was never called"
            return captured["texts"]

        def starts_at_sentence(chunk_text: str) -> bool:
            return any(chunk_text.startswith(s) for s in sentences)

        sentence_chunks = run_with_strategy("sentence")
        fixed_chunks = run_with_strategy("fixed_size")

        assert len(sentence_chunks) > 0
        # Sentence strategy: every chunk begins at a sentence boundary.
        assert all(starts_at_sentence(t) for t in sentence_chunks)
        # Fixed-size strategy: at least one chunk begins mid-sentence.
        assert any(not starts_at_sentence(t) for t in fixed_chunks)
        # The two strategies must not produce identical chunking.
        assert sentence_chunks != fixed_chunks

    def test_unknown_strategy_rejected_at_config_load(self, tmp_path):
        """An unknown chunking strategy must fail fast at config load."""
        from pydantic import ValidationError

        from rag_system.config import Config

        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(
            "documents:\n"
            "  - ./data/document.pdf\n"
            "chunking:\n"
            "  strategy: bogus_strategy\n",
            encoding="utf-8",
        )
        with pytest.raises(ValidationError, match="strategy"):
            Config.from_file(bad_yaml)

    # ------------------------------------------------------------------
    # Sparse config wiring
    # ------------------------------------------------------------------

    def test_pipeline_passes_sparse_flag_to_store_and_upsert(self):
        """config.embedding.sparse must reach QdrantStore and upsert_chunks."""
        from rag_system.ingest.storage.qdrant_store import UpsertResult

        def run_with_sparse(sparse: bool):
            config = self._make_config(
                documents=["/test/doc.pdf"],
                embedding={"api_url": "http://localhost:9931/v1", "sparse": sparse},
            )
            pages = [self._make_page("/test/doc.pdf")]
            chunks = [self._make_chunk("/test/doc.pdf")]

            with (
                patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
                patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
                patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
                patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
            ):
                proc_mock = MagicMock()
                proc_mock.extract_text.return_value = pages
                mock_proc_cls.return_value = proc_mock

                split_mock = MagicMock()
                split_mock.split.return_value = chunks
                mock_split_cls.return_value = split_mock

                emb_mock = MagicMock()
                emb_mock.embed_texts.return_value = self._make_embed_result()
                mock_emb_cls.return_value = emb_mock

                store_mock = MagicMock()
                store_mock.create_or_load_collection.return_value = None
                store_mock.upsert_chunks.return_value = UpsertResult(
                    upserted=1, skipped=[], total=1
                )
                mock_store_cls.return_value = store_mock

                from rag_system.ingest.pipeline import run_pipeline

                run_pipeline(config)

            return mock_store_cls, store_mock, emb_mock

        # sparse=False: dense-only mode must be propagated end-to-end
        store_cls, store_mock, emb_mock = run_with_sparse(False)
        store_cls.assert_called_once()
        assert store_cls.call_args.kwargs.get("sparse") is False
        store_mock.upsert_chunks.assert_called_once()
        assert store_mock.upsert_chunks.call_args.kwargs.get("require_sparse") is False
        assert emb_mock.embed_texts.call_args.kwargs.get("sparse") is False

        # sparse=True: hybrid mode must be propagated end-to-end
        store_cls, store_mock, emb_mock = run_with_sparse(True)
        assert store_cls.call_args.kwargs.get("sparse") is True
        assert store_mock.upsert_chunks.call_args.kwargs.get("require_sparse") is True
        assert emb_mock.embed_texts.call_args.kwargs.get("sparse") is True

    # ------------------------------------------------------------------
    # Down embedding server must not crash the run
    # ------------------------------------------------------------------

    def test_embedding_server_down_continues_to_next_file(self):
        """A down embedding server (APIConnectionError) must not crash the run.

        Uses the **real** Embedder (only its OpenAI client is mocked) so the
        full error path is exercised: APIConnectionError → retries →
        RuntimeError → pipeline logs the error and moves on to the next file.
        """
        from openai import APIConnectionError

        config = self._make_config(
            documents=["/test/doc_a.pdf", "/test/doc_b.pdf"],
        )

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
            patch("rag_system.ingest.embedding.embedder.OpenAI") as mock_openai_cls,
            patch("rag_system.ingest.embedding.embedder.time.sleep"),  # no real backoff
        ):
            proc_mock = MagicMock()
            proc_mock.extract_text.return_value = [self._make_page("/test/doc_a.pdf")]
            mock_proc_cls.return_value = proc_mock

            split_mock = MagicMock()
            split_mock.split.return_value = [self._make_chunk("/test/doc_a.pdf")]
            mock_split_cls.return_value = split_mock

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=0, skipped=[], total=0
            )
            mock_store_cls.return_value = store_mock

            # Simulated down server: every API call fails to connect
            mock_client = MagicMock()
            mock_client.embeddings.create.side_effect = APIConnectionError(
                request=MagicMock()
            )
            mock_openai_cls.return_value = mock_client

            from rag_system.ingest.pipeline import run_pipeline

            summary = run_pipeline(config)  # must not raise AttributeError

        # Both files were processed; the run did not abort on the first failure
        assert summary["documents_processed"] == 2
        assert summary["vectors_stored"] == 0
        # Each file recorded an embedding error instead of crashing the batch
        assert len(summary["errors"]) == 2
        for err in summary["errors"]:
            assert "Embedding failed" in err["error"]
        # The embedder retried each file's single batch (default max_retries=3)
        assert mock_client.embeddings.create.call_count == 2 * 3

    # ------------------------------------------------------------------
    # Corrupted/encrypted PDFs must not crash the run
    # ------------------------------------------------------------------

    def test_corrupt_pdf_skipped_and_run_continues(self, tmp_path):
        """A garbage non-PDF file must be logged + skipped, not crash the run.

        Uses the **real** PDFProcessor so the genuine pdfplumber exception
        is exercised end-to-end.  Verified against pdfplumber 0.11.x /
        pdfminer.six: a malformed file raises
        ``pdfplumber.utils.exceptions.PdfminerException`` wrapping pdfminer's
        ``PDFSyntaxError`` (encrypted files: ``PDFPasswordIncorrect``) —
        **neither is a ``ValueError``**, so the old
        ``except (FileNotFoundError, ValueError)`` let it abort the whole
        batch.  The pipeline must catch it, record an error for that file,
        and continue with the next file.
        """
        from pdfminer.pdfexceptions import PDFException
        from pdfplumber.utils.exceptions import PdfminerException

        from rag_system.ingest.chunking.pdf_processor import PDFProcessor

        # Garbage file: pdfplumber.open() raises PdfminerException on this.
        bad_pdf = tmp_path / "bad.pdf"
        bad_pdf.write_bytes(b"this is not a pdf, just random bytes")

        # Minimal valid one-page PDF so the run has a good file to continue with.
        good_pdf = tmp_path / "good.pdf"
        good_pdf.write_bytes(
            b"%PDF-1.4\n"
            b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n"
            b"2 0 obj\n"
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>\n"
            b"endobj\n"
            b"3 0 obj\n"
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            b"/Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >>\n"
            b"endobj\n"
            b"4 0 obj\n"
            b"<< /Length 44 >>\n"
            b"stream\n"
            b"BT /F1 24 Tf 72 720 Td (Hello world) Tj ET\n"
            b"endstream\n"
            b"endobj\n"
            b"5 0 obj\n"
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>\n"
            b"endobj\n"
            b"trailer\n<< /Size 6 /Root 1 0 R >>\n"
            b"%%EOF\n"
        )

        # Sanity: document the real exception contract from the installed
        # pdfplumber — PdfminerException wrapping a pdfminer PDFException,
        # and explicitly NOT a ValueError.
        processor = PDFProcessor()
        try:
            processor.extract_text(str(bad_pdf))
        except PdfminerException as exc:
            assert not isinstance(exc, ValueError)
            assert isinstance(exc.args[0], PDFException)
        else:
            pytest.fail("garbage PDF did not raise")

        # Both files sorted: bad.pdf first, good.pdf second — so a working
        # pipeline must survive the first file's failure to reach the second.
        config = self._make_config(documents=[str(bad_pdf), str(good_pdf)])

        with (
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder") as mock_emb_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
        ):
            split_mock = MagicMock()
            split_mock.split.return_value = [self._make_chunk(str(good_pdf))]
            mock_split_cls.return_value = split_mock

            emb_mock = MagicMock()
            emb_mock.embed_texts.return_value = self._make_embed_result(n=1)
            mock_emb_cls.return_value = emb_mock

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.return_value = 0
            store_mock.upsert_chunks.return_value = UpsertResult(
                upserted=1, skipped=[], total=1
            )
            mock_store_cls.return_value = store_mock

            from rag_system.ingest.pipeline import run_pipeline

            summary = run_pipeline(config)  # must not raise PdfminerException

        # The garbage file was logged + recorded as an error...
        assert len(summary["errors"]) == 1
        assert summary["errors"][0]["file"] == str(bad_pdf)
        # ...but the run continued and the good file was processed + stored.
        assert summary["documents_processed"] == 1
        assert summary["total_chunks"] == 1
        assert summary["vectors_stored"] == 1

    # ------------------------------------------------------------------
    # Empty chunk text must not shift neighbour embeddings
    # ------------------------------------------------------------------

    def test_empty_chunk_text_keeps_neighbour_embeddings_aligned(self):
        """An empty chunk text must not shift later chunks' embeddings.

        Uses the **real** Embedder (only its OpenAI client is mocked) so
        the genuine filter/reconstruct path is exercised. The empty chunk's slot is
        ``None`` and is skipped by the store with a warning, while its
        neighbours keep their own vectors.
        """
        from rag_system.ingest.chunking.models import Chunk

        config = self._make_config(documents=["/test/doc.pdf"])

        chunks = [
            Chunk(
                id="chunk-0",
                text="first real text",
                file_path="/test/doc.pdf",
                page_number=1,
                chunk_index=0,
            ),
            Chunk(
                id="chunk-1",
                text="",
                file_path="/test/doc.pdf",
                page_number=1,
                chunk_index=1,
            ),
            Chunk(
                id="chunk-2",
                text="last real text",
                file_path="/test/doc.pdf",
                page_number=1,
                chunk_index=2,
            ),
        ]

        def make_api_response(texts):
            """Return a mock API response with a distinct vector per text."""
            vectors = {
                "first real text": [0.1, 0.2],
                "last real text": [0.9, 0.8],
            }
            data = [
                MagicMock(index=i, embedding={"embedding": vectors[t]})
                for i, t in enumerate(texts)
            ]
            return MagicMock(
                data=data,
                model="test-model",
                usage=MagicMock(prompt_tokens=10, total_tokens=10),
            )

        captured: dict[str, list] = {}

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
            patch("rag_system.ingest.embedding.embedder.OpenAI") as mock_openai_cls,
        ):
            proc_mock = MagicMock()
            proc_mock.extract_text.return_value = [self._make_page("/test/doc.pdf")]
            mock_proc_cls.return_value = proc_mock

            split_mock = MagicMock()
            split_mock.split.return_value = chunks
            mock_split_cls.return_value = split_mock

            # Real Embedder, mocked client: the empty text is filtered out
            # before the API call, so the server sees only the non-empty texts.
            mock_client = MagicMock()
            mock_client.embeddings.create.side_effect = lambda **kwargs: (
                make_api_response(kwargs["input"])
            )
            mock_openai_cls.return_value = mock_client

            def upsert_side_effect(chunk_list, **kwargs):
                captured["chunks"] = list(chunk_list)
                return UpsertResult(
                    upserted=2,
                    skipped=[SkippedChunk(chunk_id="chunk-1", reason="missing dense")],
                    total=3,
                )

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.return_value = 0
            store_mock.upsert_chunks.side_effect = upsert_side_effect
            mock_store_cls.return_value = store_mock

            from rag_system.ingest.pipeline import run_pipeline

            summary = run_pipeline(config)

        # The API was called once with exactly the two non-empty texts
        assert mock_client.embeddings.create.call_count == 1
        assert mock_client.embeddings.create.call_args.kwargs["input"] == [
            "first real text",
            "last real text",
        ]

        # Vectors landed on the correct chunks — no shift past the empty one
        upserted_chunks = captured["chunks"]
        assert [c.id for c in upserted_chunks] == ["chunk-0", "chunk-1", "chunk-2"]
        assert upserted_chunks[0].dense_vector == [0.1, 0.2]
        assert upserted_chunks[1].dense_vector is None  # empty text → None
        assert upserted_chunks[2].dense_vector == [0.9, 0.8]  # NOT shifted

        # Sparse vectors are aligned the same way
        assert upserted_chunks[0].sparse_vector is not None
        assert upserted_chunks[1].sparse_vector is None
        assert upserted_chunks[2].sparse_vector is not None
        assert "first" in upserted_chunks[0].sparse_vector
        assert "last" in upserted_chunks[2].sparse_vector

        # Pipeline summary reflects the store skipping the empty chunk
        assert summary["total_chunks"] == 3
        assert summary["vectors_stored"] == 2
        assert summary["errors"] == []

    def test_untokenizable_chunk_degrades_per_chunk_not_per_document(self):
        """One untokenizable chunk must not fail the whole document.

        Uses the **real** Embedder (only its OpenAI client is mocked).
        The middle chunk is pure digits, for which the sparse tokenizer
        yields no tokens.  Only the affected
        chunk is dropped by the store (hybrid mode requires sparse);
        its neighbours are stored with their own vectors.
        """
        from rag_system.ingest.chunking.models import Chunk

        config = self._make_config(documents=["/test/doc.pdf"])

        chunks = [
            Chunk(
                id="chunk-0",
                text="real text one",
                file_path="/test/doc.pdf",
                page_number=1,
                chunk_index=0,
            ),
            Chunk(
                id="chunk-1",
                text="12345 67890",
                file_path="/test/doc.pdf",
                page_number=1,
                chunk_index=1,
            ),
            Chunk(
                id="chunk-2",
                text="real text two",
                file_path="/test/doc.pdf",
                page_number=1,
                chunk_index=2,
            ),
        ]

        def make_api_response(texts):
            """Return a mock API response with a distinct vector per text."""
            vectors = {
                "real text one": [0.1, 0.2],
                "12345 67890": [0.5, 0.5],
                "real text two": [0.9, 0.8],
            }
            data = [
                MagicMock(index=i, embedding={"embedding": vectors[t]})
                for i, t in enumerate(texts)
            ]
            return MagicMock(
                data=data,
                model="test-model",
                usage=MagicMock(prompt_tokens=10, total_tokens=10),
            )

        captured: dict[str, list] = {}

        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.QdrantStore") as mock_store_cls,
            patch("rag_system.ingest.embedding.embedder.OpenAI") as mock_openai_cls,
        ):
            proc_mock = MagicMock()
            proc_mock.extract_text.return_value = [self._make_page("/test/doc.pdf")]
            mock_proc_cls.return_value = proc_mock

            split_mock = MagicMock()
            split_mock.split.return_value = chunks
            mock_split_cls.return_value = split_mock

            # Real Embedder, mocked client: all three chunk texts are sent
            # to the server (empty-sparse is a client-side tokenization
            # outcome, not an API failure).
            mock_client = MagicMock()
            mock_client.embeddings.create.side_effect = lambda **kwargs: (
                make_api_response(kwargs["input"])
            )
            mock_openai_cls.return_value = mock_client

            def upsert_side_effect(chunk_list, **kwargs):
                captured["chunks"] = list(chunk_list)
                return UpsertResult(
                    upserted=2,
                    skipped=[
                        SkippedChunk(chunk_id="chunk-1", reason="missing sparse vector")
                    ],
                    total=3,
                )

            store_mock = MagicMock()
            store_mock.create_or_load_collection.return_value = None
            store_mock.delete_chunks_by_file_path.return_value = 0
            store_mock.upsert_chunks.side_effect = upsert_side_effect
            mock_store_cls.return_value = store_mock

            from rag_system.ingest.pipeline import run_pipeline

            summary = run_pipeline(config)

        # One API call for the whole batch — no RuntimeError, so no
        # file-level error was recorded for the document.
        assert mock_client.embeddings.create.call_count == 1
        assert summary["errors"] == []
        assert summary["total_chunks"] == 3
        assert summary["vectors_stored"] == 2

        # The untokenizable chunk keeps its dense vector but carries an
        # empty sparse dict; the store (hybrid mode) skipped only that
        # chunk, and the neighbours kept their own vectors.
        upserted_chunks = captured["chunks"]
        assert [c.id for c in upserted_chunks] == ["chunk-0", "chunk-1", "chunk-2"]
        assert upserted_chunks[0].dense_vector == [0.1, 0.2]
        assert upserted_chunks[1].dense_vector == [0.5, 0.5]
        assert upserted_chunks[1].sparse_vector == {}
        assert upserted_chunks[2].dense_vector == [0.9, 0.8]
        assert upserted_chunks[0].sparse_vector
        assert upserted_chunks[2].sparse_vector


# ------------------------------------------------------------------
# main() CLI integration tests
# ------------------------------------------------------------------


class TestMain:
    """Tests for the main() CLI entry point."""

    def test_main_returns_summary(self):
        """main() should return the pipeline summary dict."""
        with patch("rag_system.ingest.pipeline.Config") as mock_config_cls:
            mock_cfg = MagicMock()
            mock_cfg.documents = ["/test/doc.pdf"]
            mock_cfg.embedding = MagicMock()
            mock_cfg.embedding.api_url = "http://localhost:9931/v1"
            mock_cfg.embedding.model = "nomic-embed-text"
            mock_cfg.embedding.batch_size = 32
            mock_cfg.embedding.sparse = True
            mock_cfg.qdrant = MagicMock()
            mock_cfg.qdrant.storage_path = "./.test_qdrant_data"
            mock_cfg.qdrant.collection_name = "test_collection"
            mock_cfg.qdrant.vector_size = 768
            mock_cfg.qdrant.distance = "Cosine"
            mock_config_cls.from_file.return_value = mock_cfg

            with patch("rag_system.ingest.pipeline.run_pipeline") as mock_run:
                mock_run.return_value = {
                    "documents_processed": 1,
                    "total_pages": 1,
                    "total_chunks": 10,
                    "vectors_stored": 10,
                    "errors": [],
                }
                result = _main_cli(["--config", "/some/config.yaml"])

        assert result["documents_processed"] == 1
        mock_run.assert_called_once()

    def test_main_with_verbose(self):
        """Verbose flag should be passed through."""
        with patch("rag_system.ingest.pipeline.Config") as mock_config_cls:
            mock_cfg = MagicMock()
            mock_cfg.documents = ["/test/doc.pdf"]
            mock_cfg.embedding = MagicMock()
            mock_cfg.embedding.api_url = "http://localhost:9931/v1"
            mock_cfg.embedding.model = "nomic-embed-text"
            mock_cfg.embedding.batch_size = 32
            mock_cfg.embedding.sparse = True
            mock_cfg.qdrant = MagicMock()
            mock_cfg.qdrant.storage_path = "./.test_qdrant_data"
            mock_cfg.qdrant.collection_name = "test_collection"
            mock_cfg.qdrant.vector_size = 768
            mock_cfg.qdrant.distance = "Cosine"
            mock_config_cls.from_file.return_value = mock_cfg

            with patch("rag_system.ingest.pipeline.run_pipeline") as mock_run:
                mock_run.return_value = {
                    "documents_processed": 0,
                    "total_pages": 0,
                    "total_chunks": 0,
                    "vectors_stored": 0,
                    "errors": [],
                }
                _main_cli(["--documents", "/some/file.pdf", "-v"])

        call_kwargs = mock_run.call_args
        assert call_kwargs.kwargs.get("verbose") is True

    def test_main_uses_default_config(self):
        """Default config loading should use Config() without file."""
        with patch("rag_system.ingest.pipeline.Config") as mock_config_cls:
            mock_cfg = MagicMock()
            mock_cfg.documents = []
            mock_cfg.embedding = MagicMock()
            mock_cfg.embedding.api_url = "http://localhost:9931/v1"
            mock_cfg.embedding.model = "nomic-embed-text"
            mock_cfg.embedding.batch_size = 32
            mock_cfg.embedding.sparse = True
            mock_cfg.qdrant = MagicMock()
            mock_cfg.qdrant.storage_path = "./.test_qdrant_data"
            mock_cfg.qdrant.collection_name = "test_collection"
            mock_cfg.qdrant.vector_size = 768
            mock_cfg.qdrant.distance = "Cosine"
            mock_config_cls.return_value = mock_cfg

            with patch("rag_system.ingest.pipeline.run_pipeline") as mock_run:
                mock_run.return_value = {
                    "documents_processed": 0,
                    "total_pages": 0,
                    "total_chunks": 0,
                    "vectors_stored": 0,
                    "errors": [],
                }
                _main_cli([])

            mock_config_cls.assert_called_once()

    def test_main_cli_documents_override(self):
        """CLI --documents should override config.documents."""
        with patch("rag_system.ingest.pipeline.Config") as mock_config_cls:
            mock_cfg = MagicMock()
            mock_cfg.documents = ["/original/path.pdf"]
            mock_cfg.embedding = MagicMock()
            mock_cfg.embedding.api_url = "http://localhost:9931/v1"
            mock_cfg.embedding.model = "nomic-embed-text"
            mock_cfg.embedding.batch_size = 32
            mock_cfg.embedding.sparse = True
            mock_cfg.qdrant = MagicMock()
            mock_cfg.qdrant.storage_path = "./.test_qdrant_data"
            mock_cfg.qdrant.collection_name = "test_collection"
            mock_cfg.qdrant.vector_size = 768
            mock_cfg.qdrant.distance = "Cosine"
            mock_config_cls.return_value = mock_cfg

            with patch("rag_system.ingest.pipeline.run_pipeline") as mock_run:
                mock_run.return_value = {
                    "documents_processed": 0,
                    "total_pages": 0,
                    "total_chunks": 0,
                    "vectors_stored": 0,
                    "errors": [],
                }
                _main_cli(["--documents", "/cli/overridden.pdf"])

            assert mock_cfg.documents == ["/cli/overridden.pdf"]


# ------------------------------------------------------------------
# Pipeline component wiring
# ------------------------------------------------------------------


class TestPipelineWiring:
    """run_pipeline() passes config values to the components it builds."""

    def test_heading_size_ratio_reaches_pdf_processor(self):
        config = Config.model_validate(
            {"documents": ["/test/doc.pdf"], "chunking": {"heading_size_ratio": 1.5}}
        )
        with (
            patch("rag_system.ingest.pipeline.PDFProcessor") as mock_proc_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder"),
            patch("rag_system.ingest.pipeline.QdrantStore"),
        ):
            mock_proc_cls.return_value.extract_text.return_value = []
            mock_split_cls.return_value.split.return_value = []
            run_pipeline(config)

        mock_proc_cls.assert_called_once_with(heading_size_ratio=1.5)

    def test_html_config_reaches_html_processor(self, tmp_path):
        page = (tmp_path / "page.html").resolve()
        page.write_text("<html><body>hi</body></html>")
        config = Config.model_validate(
            {
                "documents": [str(page)],
                "html": {"strip_tags": ["nav"], "strip_classes": ["ad"]},
            }
        )
        with (
            patch("rag_system.ingest.pipeline.PDFProcessor"),
            patch("rag_system.ingest.pipeline.HTMLProcessor") as mock_html_cls,
            patch("rag_system.ingest.pipeline.TextSplitter") as mock_split_cls,
            patch("rag_system.ingest.pipeline.Embedder"),
            patch("rag_system.ingest.pipeline.QdrantStore"),
        ):
            mock_html_cls.return_value.extract_text.return_value = []
            mock_split_cls.return_value.split.return_value = []
            run_pipeline(config)

        mock_html_cls.assert_called_once_with(
            strip_tags=["nav"], strip_classes=["ad"]
        )


# ------------------------------------------------------------------
# cli() console-script entry point
# ------------------------------------------------------------------


class TestCli:
    """Tests for cli() — the installed ``rag-ingest`` entry point.

    Regression: the entry point template does ``sys.exit(cli())``, so
    ``cli()`` must return an int — never the summary dict that
    ``main()`` returns (a dict makes ``sys.exit`` print it to stderr
    and exit with code 1).
    """

    def test_cli_returns_zero(self):
        """cli() must return 0, not the summary dict."""
        with patch("rag_system.ingest.pipeline.main") as mock_main:
            mock_main.return_value = {"documents_processed": 1, "errors": []}
            rc = _cli()
        assert rc == 0
        mock_main.assert_called_once_with(None)

    def test_cli_returns_zero_even_with_errors_in_summary(self):
        """Per-file failures live in the summary, not in the exit code."""
        with patch("rag_system.ingest.pipeline.main") as mock_main:
            mock_main.return_value = {
                "documents_processed": 0,
                "errors": [{"file": "x.pdf", "error": "boom"}],
            }
            assert _cli() == 0

    def test_cli_forwards_argv(self):
        with patch("rag_system.ingest.pipeline.main") as mock_main:
            _cli(["--documents", "a.pdf", "-v"])
        mock_main.assert_called_once_with(["--documents", "a.pdf", "-v"])


# ------------------------------------------------------------------
# Utility
# ------------------------------------------------------------------


def _main_cli(*args, **kwargs):
    """Import and call main() for testing."""
    from rag_system.ingest.pipeline import main as _main

    return _main(*args, **kwargs)


def _cli(*args, **kwargs):
    """Import and call cli() for testing."""
    from rag_system.ingest.pipeline import cli as _cli_fn

    return _cli_fn(*args, **kwargs)
