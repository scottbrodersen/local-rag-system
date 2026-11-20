"""Central configuration loaded from ``config.yaml`` via Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic_settings import (
    BaseSettings,
    SettingsConfigDict,
    PydanticBaseSettingsSource,
)
from pydantic_settings.sources import YamlConfigSettingsSource


class DocumentConfig(BaseSettings):
    """Paths to documents to be processed."""

    paths: list[str] = ["./data/document.pdf"]


class ChunkingConfig(BaseSettings):
    """Parameters that control text splitting."""

    strategy: Literal["heading_aware", "sentence", "fixed_size"] = "heading_aware"
    chunk_size: int = 500
    overlap: int = 50
    max_chunk_size: int = 1000


class EmbeddingConfig(BaseSettings):
    """Settings for embedding generation."""

    api_url: str = "http://localhost:9931/v1"
    model: str = "embed-model"
    batch_size: int = 32
    sparse: bool = True
    rate_limit_delay: float = 0.0
    """Seconds to wait between each embedding batch. Set > 0 to throttle."""
    max_tokens_per_minute: int | None = None
    """Soft cap on tokens emitted per minute. ``None`` to disable."""


class QdrantConfig(BaseSettings):
    """Configuration for the Qdrant vector store."""

    storage_path: str = "./qdrant_data"
    collection_name: str = "rag_chunks"
    vector_size: int = 768
    distance: Literal["Cosine", "DotProduct", "Euclidean"] = "Cosine"
    timeout: int = 30
    """Timeout in seconds for Qdrant HTTP requests."""


def _find_config_path() -> Path:
    """Locate ``config.yaml`` by searching upward from this file and cwd."""
    here = Path(__file__).resolve().parent.parent
    for candidate in (here / "config.yaml", Path("config.yaml")):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("config.yaml not found in expected locations")


class Config(BaseSettings):
    """Top-level configuration, loaded from ``config.yaml``.

    Parameters follow the schema defined in ``config.yaml``.
    """

    model_config = SettingsConfigDict(
        extra="ignore",
    )

    documents: list[str] = []
    chunking: ChunkingConfig = ChunkingConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    qdrant: QdrantConfig = QdrantConfig()

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        config_path = _find_config_path()
        return (
            init_settings,
            env_settings,
            dotenv_settings,
            YamlConfigSettingsSource(
                settings_cls,
                yaml_file=config_path,
                yaml_file_encoding="utf-8",
            ),
        )

    @classmethod
    def from_file(cls, path: str | Path | None = None) -> Config:
        """Load configuration from a specific *config.yaml* path.

        Parameters
        ----------
        path :
            Path to the YAML file.  If ``None``, auto-detect
            ``config.yaml`` in the project root.
        """
        if path is None:
            path = _find_config_path()
        else:
            path = Path(path)
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh)
        return cls.model_validate(data)
