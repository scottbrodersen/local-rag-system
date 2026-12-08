"""Unit tests for rag_system.config (Pydantic settings models)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_system.config import ChunkingConfig, Config, HtmlConfig


class TestChunkingConfig:
    def test_defaults(self):
        cfg = ChunkingConfig()
        assert cfg.strategy == "heading_aware"
        assert cfg.chunk_size == 500
        assert cfg.overlap == 50
        assert cfg.max_chunk_size == 1000
        assert cfg.heading_size_ratio == 1.2

    def test_custom_ratio(self):
        assert ChunkingConfig(heading_size_ratio=1.5).heading_size_ratio == 1.5

    @pytest.mark.parametrize("bad", [1.0, 0.5, 0.0, -1.0])
    def test_ratio_must_exceed_one(self, bad):
        with pytest.raises(ValidationError, match="heading_size_ratio"):
            ChunkingConfig(heading_size_ratio=bad)


class TestHtmlConfig:
    def test_defaults(self):
        cfg = HtmlConfig()
        assert cfg.strip_tags == []
        assert cfg.strip_classes == []

    def test_values_from_kwargs(self):
        cfg = HtmlConfig(strip_tags=["nav", "footer"], strip_classes=["ad"])
        assert cfg.strip_tags == ["nav", "footer"]
        assert cfg.strip_classes == ["ad"]

    def test_loads_from_yaml_file(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(
            "html:\n"
            "  strip_tags: [nav, footer]\n"
            "  strip_classes: [sidebar]\n",
            encoding="utf-8",
        )
        cfg = Config.from_file(path)
        assert cfg.html.strip_tags == ["nav", "footer"]
        assert cfg.html.strip_classes == ["sidebar"]

    def test_unknown_keys_ignored(self, tmp_path):
        path = tmp_path / "config.yaml"
        path.write_text(
            "html:\n"
            "  strip_tags: [nav]\n"
            "  bogus_key: 123\n",
            encoding="utf-8",
        )
        cfg = Config.from_file(path)
        assert cfg.html.strip_tags == ["nav"]
        assert cfg.html.strip_classes == []
        assert getattr(cfg.html, "bogus_key", None) is None
