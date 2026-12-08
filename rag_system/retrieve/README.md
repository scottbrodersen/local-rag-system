# `retrieve` — Search & Answer Package

The `retrieve` package is the query side of the RAG system. Given a user
question, it finds the most relevant chunks in the Qdrant vector store
(built by the `ingest` package) and uses a local LLM to generate a
grounded, cited answer. It also maintains a multi-turn conversation
memory so follow-up questions ("and what about solar?") work naturally.

The package has three layers:

| Layer | Component | Role |
| --- | --- | --- |
| Front end | `Console` (`console.py`) | Interactive session: prompts for questions, streams answers, prints sources, handles commands and errors. |
| Agent | `AnswerAgent` (`agent/answer_generator.py`) | Orchestrates one question: search → optional re-rank → build prompt → LLM → response with citations and confidence. |
| Search | `HybridSearcher` (`search/hybrid_search.py`) | Runs the dense (semantic) and sparse (keyword) legs sequentially, then merges the ranked lists. |

Supporting pieces:

- **`Conversation`** (`agent/conversation.py`) — stores turn history,
  enforces a turn cap, and compacts older turns into an LLM-written
  summary when the context approaches the model's window.
- **`PromptBuilder`** (`agent/prompt_builder.py`) — renders the answer
  prompt (system instructions + retrieved chunks with citations +
  conversation context + question) and the compaction prompt.
- **`LLMReranker`** (`search/reranker.py`) — optional stage that asks
  the LLM to score each candidate chunk 0.0–1.0, re-orders them, and
  drops chunks below `min_confidence`.
- **`SearchResult` / `SearchResults`** (`search/models.py`) — data
  models; each result carries its RRF score plus the raw dense/sparse
  scores and (if applied) the rerank score.
- **`SearchError`** and its subclasses **`EmbeddingError`** /
  **`VectorStoreError`** (`search/errors.py`) — distinguish
  infrastructure outages from a legitimate "no matches".

## How it works

For each question, `AnswerAgent` runs this pipeline:

1. **Embed the query.** The query is embedded (dense + sparse in one
   call) by the same `Embedder` used at ingest time, so both sides use
   the same token→index mapping.
2. **Hybrid search.** Two legs run against Qdrant: a *dense* leg
   (semantic similarity) and a *sparse* leg (keyword matching). Each
   leg returns its top `top_k_dense` / `top_k_sparse` candidates, and
   the two ranked lists are merged with **Reciprocal Rank Fusion
   (RRF)**: `score(doc) = Σ 1 / (rrf_k + rank)`. RRF is rank-based, so
   it combines the two heterogeneous score scales without
   normalization. The top `final_k` chunks are kept.
3. **Optional re-ranking.** If re-ranking is enabled (`retrieve.search.rerank: true`), the LLM scores
   each candidate for relevance; chunks below `min_confidence` are
   dropped. On any LLM failure it falls back to the RRF order —
   re-ranking is a refinement, never a hard dependency.
4. **Build the prompt.** The prompt combines fixed system instructions
   ("the retrieved chunks are your ONLY source of information"), the
   chunks each followed by a `[Source: file, page N]` citation, the
   conversation context, and the question.
5. **Generate the answer.** The chat model (a local LLM server with an
   OpenAI-compatible API, e.g. llama.cpp, vLLM, or llamafile) streams
   the completion; the
   console prints each chunk as it arrives.
6. **Record the exchange.** The turn is added to the `Conversation`,
   which may compact older turns before the next prompt is built.

**Failure behavior** is deliberate:

- Search returned no chunks → fixed "I don't have information about
  that in the documents" message (no LLM call, no turn recorded).
- Re-ranker dropped every candidate (all scored below `min_confidence`)
  → same no-info message (no LLM call, no turn recorded).
- LLM unavailable or empty completion → fixed "currently unavailable"
  message (no turn recorded, so the user can just retry).
- Embedding or Qdrant failure → raised as `EmbeddingError` /
  `VectorStoreError`; the console prints a specific, actionable message
  ("is the Qdrant store running?", "is the embedding server running?") and the
  session continues.
- Compaction summarizer fails → all turns are kept verbatim; nothing is
  ever silently dropped.

## Architecture

```mermaid
flowchart TD
    subgraph Console["Console (console.py)"]
        UI["Session loop<br/>prompt, spinner, commands,<br/>error mapping"]
    end

    subgraph Agent["AnswerAgent (agent/answer_generator.py)"]
        AGENT["Orchestration:<br/>search → rerank → prompt → LLM → response"]
        CONV["Conversation<br/>turn history + compaction"]
        PB["PromptBuilder<br/>answer & compaction prompts"]
    end

    subgraph Search["search/"]
        HS["HybridSearcher<br/>dense + sparse legs, RRF merge"]
        RR["LLMReranker (optional)<br/>LLM relevance scoring"]
    end

    subgraph External["External services (ingest package clients)"]
        EMB["Embedder<br/>(local embedding server)"]
        QD["QdrantStore<br/>(Qdrant collection)"]
        LLM["Chat LLM<br/>(local OpenAI-compatible server)"]
    end

    UI -->|"question"| AGENT
    AGENT -->|"streamed text + AnswerResponse"| UI
    AGENT --> HS
    AGENT --> RR
    AGENT --> CONV
    AGENT --> PB
    HS -->|"embed query"| EMB
    HS -->|"dense query"| QD
    HS -->|"sparse query"| QD
    RR -->|"score candidates"| LLM
    CONV -->|"compaction summary"| LLM
    AGENT -->|"streaming completion"| LLM
```

## Configuration

All settings live in the `retrieve:` section of `config.yaml` (loaded
via `rag_system/config.py`, which is shared with the `ingest` package).
Defaults are shown in parentheses.

### `retrieve.llm` — the chat model

| Option | Default | What it does |
| --- | --- | --- |
| `api_url` | `http://localhost:9931/v1` | OpenAI-compatible endpoint of the local chat-model server. |
| `model` | `chat-model` | Model name/alias the server serves the chat model under. |
| `max_tokens` | `8192` | Maximum output tokens per response (must be ≥ 1). |
| `temperature` | `0.1` | Sampling temperature, kept low for factual answers (must be 0.0–2.0). |

**Decision:** `max_tokens` should comfortably exceed your longest
expected answer, but stay well under the model's context window — it
caps the *output* side. `temperature` should stay near 0 for grounded
answers; raising it makes answers more varied but less faithful to the
source chunks.

### `retrieve.search` — hybrid search

| Option | Default | What it does |
| --- | --- | --- |
| `top_k_dense` | `10` | Candidates taken from the dense (semantic) leg. |
| `top_k_sparse` | `10` | Candidates taken from the sparse (keyword) leg. |
| `final_k` | `5` | Merged results kept after RRF — these become the chunks in the prompt. |
| `rrf_k` | `10` | RRF smoothing constant. Smaller values weight top ranks more heavily; the classic published value is 60. |
| `rerank` | `false` | Whether to run the LLM re-ranker on the merged candidates before answer generation. `false` answers from the RRF ranking alone (no extra LLM call). |
| `min_confidence` | `0.3` | Relevance threshold for the reranker: chunks scoring below it are dropped. Only used when `rerank` is `true`. |

**Decisions:**

- **`top_k_dense` / `top_k_sparse`** control recall. Larger values
  catch more candidates but make the RRF merge (and the reranker's LLM
  call) do more work. 10 per leg is a sensible default.
- **`final_k`** controls how much evidence reaches the LLM. Each chunk
  consumes context-window tokens, so this is the main trade-off between
  answer quality and context budget. Keep it ≤ the per-leg top-k values.
- **`rrf_k`** is the one knob most users should leave alone. It shapes
  how much the *rank* (vs. the raw score) matters: small values make
  the #1 hit dominate, large values flatten the ranking. The literature
  default is 60; the project default is 10, which favors top-ranked
  hits.
- **`rerank`** trades one extra LLM call per question for better
  candidate selection. Enable it when RRF scores are often ambiguous
  (top candidates close together) and the LLM can tell them apart;
  disable it to keep responses fast. It reuses the same chat model and
  endpoint as answer generation (`retrieve.llm`).

### `retrieve.context` — conversation memory

| Option | Default | What it does |
| --- | --- | --- |
| `max_context_tokens` | `4096` | The chat model's context window in tokens; compaction is triggered at `compaction_threshold` × this value. Set it to match the window of the model you run (the repo's `config.yaml` uses 65536). |
| `max_history_turns` | `20` | Hard cap on turns kept in memory; oldest turns are dropped when exceeded. |
| `compaction_threshold` | `0.8` | Fraction of the model's context window at which older turns are summarized (0.8 = compact at 80%). Must be in (0, 1]. |
| `compaction_keep_recent` | `5` | Most recent turns kept verbatim after a compaction, as long as they fit the token budget — if they alone exceed it, the oldest of them are folded into the summary too. Must be ≤ `max_history_turns`. |

**Decisions:**

- **`max_context_tokens`** must match the context window of the model
  you actually run. Set it too small and the conversation compacts (or
  overflows) sooner than it needs to; set it too large and prompts can
  exceed the window and fail.
- **`compaction_threshold`** is the balance between context budget and
  summarization cost. Too low and the LLM spends a call summarizing
  often; too high and prompts risk overflowing the window.
- **`compaction_keep_recent`** determines how much recent detail
  survives compaction. The most recent turns are the ones follow-up
  questions usually refer to, so keep this at 3–5. It is a preference,
  not a guarantee: if the kept turns alone exceed the token budget,
  compaction folds the oldest of them into the summary as well, so
  the context always comes back under budget.
- Note the two mechanisms: compaction *summarizes* older turns (lossy
  but bounded), while the turn cap *drops* them (only a safety net).
  If the cap is hit, turns are dropped without summarizing — a warning
  is logged.

### Related settings outside `retrieve`

The retrieval workflow also depends on two sections owned by `ingest`:

- **`embedding`** — the embedder used to embed *queries* at search
  time must match the one used to embed *documents* at ingest time
  (same `api_url` and `model`, so query and document vectors live in
  the same space). Note the sparse leg is asymmetric: the retrieve
  side *always* generates a sparse query vector (the `sparse` config
  flag is not consulted at query time), so what matters is whether
  **ingest** ran with `sparse: true` — that is what gives the
  collection a sparse vector space. If ingest ran dense-only, the
  sparse leg does not quietly find nothing: any question whose query
  produces keyword tokens fails with `VectorStoreError` (a query with
  no tokens at all skips the sparse leg and answers from the dense leg
  alone).
- **`qdrant`** — `storage_path` and `collection_name` must point at
  the data ingest wrote, and `vector_size` must match (a
  wrong-dimensional query vector is rejected). A mismatched name or
  path does *not* raise an error: the console calls
  `create_or_load_collection()`, which silently creates a fresh empty
  collection, so every question gets the "no information" fallback —
  if results look empty, check the log for a `Creating collection …`
  line. (`distance` is fixed at collection creation and does not
  affect queries, so a mismatched value is harmless here; and
  `VectorStoreError` for a missing collection only occurs when the
  store is used directly, without creating the collection first.)
