"""Embedding generation via llama.cpp's OpenAI-compatible API."""

from __future__ import annotations

import configparser
import logging
import re
import threading
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from openai import APIError, OpenAI, RateLimitError

logger = logging.getLogger(__name__)


@dataclass
class EmbeddingResult:
    """Result of embedding a batch of texts.

    The vector lists are aligned to the *original* input: slot *i*
    corresponds to input text *i*.  Skipped (empty or whitespace-only)
    texts get a ``None`` slot in both lists, and a non-empty text that
    tokenized to zero valid tokens keeps its dense vector with an empty
    sparse dict, so positional consumers never see shifted embeddings.
    """

    dense_vectors: list[list[float] | None]
    """Dense embedding vectors, one slot per input text, in input order.

    ``None`` marks a text that was skipped (empty/whitespace-only).
    """

    sparse_vectors: list[dict[str, float] | None]
    """Sparse vectors as {token: tf_value} dicts, one slot per input text,
    in input order. 
    An *empty* dict marks non-empty text that tokenized to zero valid
    tokens: its dense vector is still available and the store
    decides per chunk whether to keep it.
    """

    @property
    def count(self) -> int:
        return len(self.dense_vectors)


class Embedder:
    """Generate dense and sparse embeddings for text batches.

    Connects to llama.cpp's `llama-server` via the OpenAI-compatible
    API endpoint.  Dense vectors come from the model; sparse vectors
    are generated client-side using term-frequency scoring.

    Parameters
    ----------
    api_url :
        llama.cpp server URL, e.g. ``http://localhost:9931/v1``.
    model :
        Model identifier — the alias the llama.cpp server serves the
        model under (e.g. ``embed-model`` in multi-model mode).
    batch_size :
        Number of texts to embed in a single API call.
    max_retries :
        Maximum retry attempts on transient failures.
    backoff_factor :
        Base delay (seconds) between retries; delay doubles each attempt.
    rate_limit_delay :
        Fixed delay (seconds) between each batch request to avoid
        overwhelming the embedding server. Set to ``0`` to disable.
    max_tokens_per_minute :
        Optional soft limit on tokens per minute.  If set, the embedder
        tracks cumulative token usage and pauses when the estimated rate
        exceeds this limit.  Requires ``rate_limit_delay > 0``.
    """

    def __init__(
        self,
        api_url: str = "http://localhost:9931/v1",
        model: str | None = None,
        batch_size: int = 32,
        max_retries: int = 3,
        backoff_factor: float = 1.0,
        rate_limit_delay: float = 0.0,
        max_tokens_per_minute: int | None = None,
    ) -> None:
        # Auto-detect model from models.ini if not explicitly provided
        if model is None:
            model = _detect_model()
        self.client = OpenAI(
            # todo: get api-key from config
            api_key="not-needed",  # llama.cpp doesn't require a key
            base_url=api_url,
            max_retries=0,  # we handle retries ourselves
        )
        self.model = model
        self.batch_size = batch_size
        self.max_retries = max_retries
        self.backoff_factor = backoff_factor
        self.rate_limit_delay = rate_limit_delay
        self.max_tokens_per_minute = max_tokens_per_minute

        # Rate-limit tracking state
        self._tokens_emitted: list[tuple[float, int]] = []  # (timestamp, token_count)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Rate limiting
    # ------------------------------------------------------------------

    @staticmethod
    def _estimate_tokens(text: str) -> int:
        """Rough token count: ~4 chars per token."""
        return max(1, len(text) // 4)

    def _enforce_rate_limit(self, batch_texts: list[str]) -> None:
        """Sleep if rate limiting is active.

        Parameters
        ----------
        batch_texts :
            Texts in the current batch.  Their combined length is
            converted to an estimated token count via
            ``_estimate_tokens`` (~4 chars per token) and charged
            against the ``max_tokens_per_minute`` budget.
        """
        if self.rate_limit_delay <= 0 and self.max_tokens_per_minute is None:
            return

        # Fixed delay between batches
        if self.rate_limit_delay > 0:
            time.sleep(self.rate_limit_delay)

        # Token-rate limit
        if self.max_tokens_per_minute is not None:
            full_batch_text = "".join(batch_texts)
            estimated_tokens = self._estimate_tokens(full_batch_text)
            now = time.time()
            window = 60.0  # 1-minute sliding window

            with self._lock:
                # Prune old entries outside the window
                self._tokens_emitted = [
                    (ts, toks) for ts, toks in self._tokens_emitted if now - ts < window
                ]

                # Calculate tokens emitted in the last minute
                tokens_in_window = sum(toks for _, toks in self._tokens_emitted)
                remaining = self.max_tokens_per_minute - tokens_in_window

                if remaining <= 0 and self._tokens_emitted:
                    # Find oldest entry to determine sleep duration
                    oldest_ts = min(ts for ts, _ in self._tokens_emitted)
                    sleep_until = oldest_ts + window - now
                    logger.debug(
                        "Token rate limit reached — pausing %.1fs",
                        max(0, sleep_until),
                    )
                    time.sleep(max(0, sleep_until))
                    # Refresh the clock and prune again.
                    now = time.time()
                    self._tokens_emitted = [
                        (ts, toks)
                        for ts, toks in self._tokens_emitted
                        if now - ts < window
                    ]

                # Record this batch
                self._tokens_emitted.append((now, estimated_tokens))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def embed_texts(
        self,
        texts: list[str],
        *,
        sparse: bool = True,
    ) -> EmbeddingResult:
        """Embed a list of texts.

        Parameters
        ----------
        texts :
            Texts to embed.  Empty or whitespace-only strings are
            skipped and get a ``None`` slot, so the returned vectors
            stay aligned to *texts* by position.
        sparse :
            Whether to generate sparse (BM25-like) vectors.

        Returns
        -------
        EmbeddingResult
            Dense and sparse vectors aligned to the input order;
            ``None`` marks skipped (empty) texts.  A non-empty text with
            no valid tokens keeps its dense vector and an empty sparse
            dict (with a warning), so one such text does not fail the
            whole batch.
        """
        if not texts:
            return EmbeddingResult(
                dense_vectors=[],
                sparse_vectors=[],
            )

        # Filter empty texts but track indices so we can reconstruct
        valid_indices: list[int] = []
        valid_texts: list[str] = []
        for i, text in enumerate(texts):
            if text and text.strip():
                valid_indices.append(i)
                valid_texts.append(text)

        # Embed in batches
        all_dense: list[tuple[int, list[float]]] = []
        all_sparse: list[tuple[int, dict[str, float]]] = []

        for batch_start in range(0, len(valid_texts), self.batch_size):
            batch = valid_texts[batch_start : batch_start + self.batch_size]
            batch_indices = valid_indices[batch_start : batch_start + self.batch_size]

            # Enforce rate limit before each batch
            self._enforce_rate_limit(batch)

            dense_batch = self._embed_batch(batch)
            sparse_batch = self._tokenize_to_sparse(batch) if sparse else []

            for idx, (text_idx, dense_vec) in enumerate(
                zip(batch_indices, dense_batch)
            ):
                all_dense.append((text_idx, dense_vec))
                if sparse_batch:
                    all_sparse.append((text_idx, sparse_batch[idx]))

        # Reconstruct aligned to the *original* input positions.  Empty
        # texts were skipped above, so their slots stay None.  This keeps
        # the result lists positionally aligned with `texts`, so consumers
        # can attach vectors index-for-index: a skipped text must never
        # shift a neighbour's embedding onto its own slot.
        dense_vectors: list[list[float] | None] = [None] * len(texts)
        sparse_vectors: list[dict[str, float] | None] = [None] * len(texts)
        for idx, vec in all_dense:
            dense_vectors[idx] = vec
        for idx, vec in all_sparse:
            sparse_vectors[idx] = vec

        # Degrade per chunk, not per document: a non-empty text that
        # tokenizes to zero valid tokens (all digits/symbols/non-ASCII)
        # keeps an *empty* sparse dict instead of failing the whole
        # batch.  Log a warning naming the affected *original* input
        # indices and leave those sparse vectors empty; the store then
        # decides per chunk (in hybrid mode it skips just that chunk
        # with a "missing sparse vector" reason), so one numeric page
        # does not kill the document.  ``None`` slots are
        # skipped-empty-text placeholders
        # so they are excluded from this check.
        empty_sparse_indices = [
            i for i, sv in enumerate(sparse_vectors) if sv is not None and not sv
        ]
        if empty_sparse_indices:
            logger.warning(
                "No valid tokens for sparse embedding in %d text(s) "
                "(input indices %s); leaving their sparse vectors empty",
                len(empty_sparse_indices),
                empty_sparse_indices,
            )

        return EmbeddingResult(
            dense_vectors=dense_vectors,
            sparse_vectors=sparse_vectors,
        )

    # ------------------------------------------------------------------
    # Dense embedding (via llama.cpp)
    # ------------------------------------------------------------------

    def _embed_batch(self, texts: list[str]) -> list[list[float]]:
        """Embed a single batch of texts via the OpenAI-compatible API."""
        for attempt in range(1, self.max_retries + 1):
            try:
                response = self.client.embeddings.create(
                    model=self.model,
                    input=texts,
                )
                # Sort by index to preserve order (API may reorder)
                vectors = [
                    dict(e.embedding)["embedding"]
                    if isinstance(e.embedding, dict)
                    else e.embedding
                    for e in sorted(response.data, key=lambda x: x.index or 0)
                ]
                return vectors

            except RateLimitError as exc:
                if attempt < self.max_retries:
                    wait = self.backoff_factor * (2 ** (attempt - 1))
                    logger.warning(
                        "Rate limited — retrying in %.1fs (attempt %d/%d)",
                        wait,
                        attempt,
                        self.max_retries,
                    )
                    time.sleep(wait)
                else:
                    raise RuntimeError(
                        f"Rate limit exceeded after {self.max_retries} retries"
                    ) from exc

            except APIError as exc:
                # APIConnectionError (e.g. server down) has no status_code —
                # treat a missing status as retryable along with 5xx.
                status = getattr(exc, "status_code", None)
                retryable = status is None or status >= 500
                if attempt < self.max_retries and retryable:
                    wait = self.backoff_factor * (2 ** (attempt - 1))
                    if status is not None:
                        logger.warning(
                            "Server error %d — retrying in %.1fs (attempt %d/%d)",
                            status,
                            wait,
                            attempt,
                            self.max_retries,
                        )
                    else:
                        logger.warning(
                            "Connection error — retrying in %.1fs (attempt %d/%d)",
                            wait,
                            attempt,
                            self.max_retries,
                        )
                    time.sleep(wait)
                else:
                    raise RuntimeError(f"Embedding failed: {exc}") from exc

        # Should not reach here, but satisfy the type checker
        return []

    # ------------------------------------------------------------------
    # Sparse vector generation
    # ------------------------------------------------------------------

    # Tokenization: lowercase, strip non-alphanumeric, keep tokens >= 2 chars
    _TOKEN_RE: ClassVar[re.Pattern] = re.compile(r"[a-z_][a-z_0-9]{1,}")

    def _tokenize_to_sparse(self, texts: list[str]) -> list[dict[str, float]]:
        """Convert texts to sparse vectors using term frequency.

        Each text becomes a dict mapping token (as string) to its
        term-frequency score, scaled by document length normalization.
        """
        results: list[dict[str, float]] = []
        for text in texts:
            tokens = self._tokenize(text)
            if not tokens:
                results.append({})
                continue

            # Term frequency
            tf = Counter(tokens)
            max_tf = max(tf.values())

            # Normalize: 0.5 + 0.5 * (tf / max_tf) — BM25-ish boost
            sparse_vec: dict[str, float] = {}
            for token, count in tf.items():
                score = 0.5 + 0.5 * (count / max_tf)
                sparse_vec[token] = round(score, 4)

            results.append(sparse_vec)

        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """Extract lowercase alphanumeric tokens from text."""
        return Embedder._TOKEN_RE.findall(text.lower())


# ---------------------------------------------------------------------------
# Model discovery from models.ini
# ---------------------------------------------------------------------------

_DEFAULT_EMBED_MODEL = "embed-model"


def _detect_model() -> str:
    """Auto-detect the embedding model alias from *models.ini*.

    In llama.cpp's multi-model mode each ``models.ini`` section is served
    by the OpenAI-compatible API **under its section name**, so requests
    must use the section alias (e.g. ``embed-model``) rather than the
    GGUF file name.

    Looks for a ``models.ini`` file in the project root (one or more
    directories up from this file) and returns the name of the section
    marked ``embedding = true`` — llama.cpp's marker for an embedding
    model — so detection stays correct even if the section is renamed.

    Returns
    -------
    str
        The detected model alias, or ``_DEFAULT_EMBED_MODEL`` on failure.
    """
    here = Path(__file__).resolve().parent
    for parent in (here, *here.parents):
        ini = parent / "models.ini"
        if not ini.is_file():
            continue
        try:
            cp = configparser.ConfigParser()
            cp.read(ini)
            for section in cp.sections():
                if cp.getboolean(section, "embedding", fallback=False):
                    logger.debug("Detected embed model alias from %s: %s", ini, section)
                    return section
        except Exception as exc:  # noqa: BLE001
            logger.debug("Failed to parse models.ini (%s), using default", exc)
            return _DEFAULT_EMBED_MODEL
        logger.debug("No embedding model in %s, using default", ini)
        return _DEFAULT_EMBED_MODEL

    logger.debug("models.ini not found, using default")
    return _DEFAULT_EMBED_MODEL
