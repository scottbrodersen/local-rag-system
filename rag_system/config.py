"""Central configuration loaded from ``config.yaml`` via Pydantic Settings."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import field_validator, model_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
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
    heading_size_ratio: float = 1.2
    """Heading-candidate size threshold (heading_aware strategy only):
    a word whose font height is at least body height × this is treated
    as a heading candidate. Must be > 1.0; raise (e.g. 1.5) for
    low-contrast documents to reduce false positives."""

    @field_validator("heading_size_ratio")
    @classmethod
    def _heading_size_ratio_gt_one(cls, value: float) -> float:
        if value <= 1.0:
            raise ValueError(f"heading_size_ratio must be > 1.0, got {value}")
        return value


class HtmlConfig(BaseSettings):
    """Settings for HTML document ingestion.

    strip_tags / strip_classes name elements to remove (with their entire
    subtree) before Markdown conversion. Tag names are matched
    case-insensitively (lxml lowercases HTML tags); class names are
    matched case-sensitively, as in CSS. Elements listed in both are
    removed once. Built-in non-content elements (head, title, script,
    style, noscript, template) are always stripped regardless of config.
    """

    model_config = SettingsConfigDict(extra="ignore")

    strip_tags: list[str] = []
    strip_classes: list[str] = []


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


class LLMConfig(BaseSettings):
    """Settings for the chat-completion (answer generation) LLM.

    Attributes:
        api_url: OpenAI-compatible chat endpoint of the local LLM
            server (any program that serves an OpenAI-compatible API).
        model: Name/alias the server serves the chat model under.
        max_tokens: Maximum output tokens per generated response. For
            reasoning models, thinking tokens count against this budget,
            so it must cover thinking plus the answer — the deployment
            chat model runs with high reasoning effort (see models.ini).
        temperature: Sampling temperature; kept low for factual answers.
    """

    api_url: str = "http://localhost:9931/v1"
    model: str = "chat-model"
    max_tokens: int = 8192
    temperature: float = 0.1

    @field_validator("max_tokens")
    @classmethod
    def _max_tokens_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"max_tokens must be >= 1, got {value}")
        return value

    @field_validator("temperature")
    @classmethod
    def _temperature_in_range(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError(f"temperature must be within [0, 2], got {value}")
        return value


class SearchConfig(BaseSettings):
    """Settings for hybrid (dense + sparse) search.

    Attributes:
        top_k_dense: Number of candidates from the dense (semantic) leg.
        top_k_sparse: Number of candidates from the sparse (keyword) leg.
        final_k: Number of merged results kept after RRF ranking.
        rrf_k: Smoothing constant for Reciprocal Rank Fusion.  A smaller
            value gives more weight to top ranks; the classic value is 60.
        rerank: Whether to run the optional LLM re-ranker on the merged
            candidates before answer generation.  ``False`` answers from
            the RRF ranking alone (no extra LLM call).
        min_confidence: Minimum relevance score for a chunk (used by the
            reranker; unused by the search module).
    """

    top_k_dense: int = 10
    top_k_sparse: int = 10
    final_k: int = 5
    rrf_k: int = 10
    rerank: bool = False
    min_confidence: float = 0.3

    @field_validator("top_k_dense", "top_k_sparse", "final_k")
    @classmethod
    def _top_k_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"top_k must be >= 1, got {value}")
        return value

    @field_validator("rrf_k")
    @classmethod
    def _rrf_k_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"rrf_k must be >= 1, got {value}")
        return value

    @field_validator("min_confidence")
    @classmethod
    def _confidence_in_range(cls, value: float) -> float:
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"min_confidence must be within [0, 1], got {value}")
        return value


class ContextConfig(BaseSettings):
    """Settings for conversation memory & context compaction.

    Attributes:
        max_context_tokens: The chat model's context window in tokens;
            compaction triggers when the estimated context size reaches
            ``compaction_threshold`` × ``max_context_tokens``.
        max_history_turns: Hard cap on the turns kept in memory. When
            the history grows past it, the oldest turns are dropped.
        compaction_threshold: Fraction of the model's context window at
            which older turns are summarized into a compact summary
            (e.g. ``0.8`` = compact at 80% of the window).
        compaction_keep_recent: Number of most recent turns kept
            verbatim after a compaction, as long as they fit within
            the token budget; if they alone exceed it, the oldest of
            them are folded into the summary as well.
    """

    max_context_tokens: int = 4096
    max_history_turns: int = 20
    compaction_threshold: float = 0.8
    compaction_keep_recent: int = 5

    @field_validator("max_context_tokens")
    @classmethod
    def _context_tokens_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"max_context_tokens must be >= 1, got {value}")
        return value

    @field_validator("max_history_turns", "compaction_keep_recent")
    @classmethod
    def _turn_counts_positive(cls, value: int) -> int:
        if value < 1:
            raise ValueError(f"turn count must be >= 1, got {value}")
        return value

    @field_validator("compaction_threshold")
    @classmethod
    def _threshold_in_range(cls, value: float) -> float:
        if not 0.0 < value <= 1.0:
            raise ValueError(f"compaction_threshold must be within (0, 1], got {value}")
        return value

    @model_validator(mode="after")
    def _keep_recent_within_cap(self) -> ContextConfig:
        if self.compaction_keep_recent > self.max_history_turns:
            raise ValueError(
                "compaction_keep_recent must be <= max_history_turns "
                f"({self.compaction_keep_recent} > {self.max_history_turns})"
            )
        return self


class RetrievalConfig(BaseSettings):
    """Settings for the retrieval & agent workflow.

    Attributes:
        llm: Chat-completion model settings (answer generation and
            compaction).
        search: Hybrid search settings.
        context: Conversation memory & compaction settings.
    """

    llm: LLMConfig = LLMConfig()
    search: SearchConfig = SearchConfig()
    context: ContextConfig = ContextConfig()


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
    html: HtmlConfig = HtmlConfig()
    embedding: EmbeddingConfig = EmbeddingConfig()
    qdrant: QdrantConfig = QdrantConfig()
    retrieve: RetrievalConfig = RetrievalConfig()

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
