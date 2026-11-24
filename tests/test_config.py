"""Unit tests for rag_system.config (Pydantic settings models)."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_system.config import ChunkingConfig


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
