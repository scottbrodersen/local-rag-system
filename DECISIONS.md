# DECISIONS.md — Decision Log

Running log of the decisions made while implementing the **HTML ingestion** feature
(plan: [`HTML.md`](HTML.md)). Read this before picking up any unimplemented task:
it records both the feature contract and the non-obvious implementation choices,
so the project history makes sense in a fresh context.

---

## 1. Feature contract (confirmed decisions from HTML.md)

These 12 decisions were confirmed before implementation and govern all tasks:

| # | Decision | Choice |
|---|----------|--------|
| 1 | Input source | Local `.html` / `.htm` files only (no URL fetching) |
| 2 | Libraries | BeautifulSoup (`lxml` parser) for parsing/stripping + `markdownify` for HTML→Markdown |
| 3 | Strip rules | Global `html:` section in `config.yaml` (`strip_tags`, `strip_classes`), applied to every HTML document |
| 4 | Headings | `<h1>`–`<h6>` mapped to `PageChunk.headings` so `heading_aware` chunking works on HTML |
| 5 | Page model | Each HTML file = one "page" (`page_number = 1`) |
| 6 | Payload | New `source_type` payload field (`"pdf"` / `"html"`) |
| 7 | Conversion | Links kept as `[text](href)`; images stripped; tables → Markdown tables |
| 8 | Malformed HTML | Lenient parsing via `lxml` |
| 9 | Strip semantics | Remove the matched element **and its entire subtree** |
| 10 | Extensions | `.html` and `.htm` |
| 11 | Mixed runs | One `ingest` run processes PDFs and HTMLs discovered in the same `documents` paths |
| 12 | Scope | Includes `pyproject.toml`, `config.yaml`/`config.py`, both READMEs, and full test coverage |

Data-model rule derived from the plan: `source_type` is a **new defaulted field**
(`"pdf"`) on `PageChunk` and `Chunk`, so existing call sites, tests, and stored PDF
chunks keep working untouched; retrieve needs no changes.

## 2. Verified environment & library facts (this checkout)

Probed directly, not assumed:

- **The venv was rebuilt on 2026-12-08 after the project rename.** The project was
  once named `rag-vector-ingest-agent`; the rename left the old venv broken in two
  ways: 20 scripts in `.venv/bin/` (pip, pytest, all console scripts, and all three
  `activate` variants) still referenced the deleted old path, and `activate`'s
  hardcoded `VIRTUAL_ENV` meant `. .venv/bin/activate && python` silently resolved to
  pyenv's *global* interpreter — so `make` targets were not actually running in the
  venv. Fixed with `rm -rf .venv && make install`. After the rebuild bare `pip` works
  again, so HTML.md's "always use `python -m pip`" workaround is **obsolete**.
  Side effect: `ruff` (manually installed, never declared in `pyproject.toml`, not
  imported by project code) is no longer in the venv; a few transitive deps moved to
  newer patch versions (e.g. openai 3.57→3.66).
- venv interpreter: **Python 3.15.1** (pyenv).
- Installed versions (post-rebuild): `pydantic 2.14.4`, `pydantic-settings 2.16.4`,
  `pytest 9.2.0`, `qdrant-client 1.20.0`, `openai 3.66.0`, `pdfplumber 0.11.11`,
  `pdfminer.six 20260107`, `PyYAML 6.0.4`, `beautifulsoup4 4.15.0`, `lxml 6.2.1`,
  `markdownify 1.2.4`.
- **`pydantic-settings` (verified on 2.16.3, re-verified on 2.16.4): `BaseSettings`
  defaults to `extra="forbid"`** (not `ignore`). Nested settings models validate
  against their *own* `model_config`, not the parent's — so a parent's
  `extra="ignore"` does not cover unknown keys in nested sections. (See Task 2 below.)
- `markdownify` has **no `__version__` attribute** — check versions via
  `importlib.metadata.version("markdownify")` or `pip show`.
- Library API facts verified against the installed versions (full list in HTML.md):
  `MarkdownConverter(**options)` takes keyword options; **`heading_style` defaults to
  `"underlined"` (SETEXT), so Task 4 must pass `heading_style="ATX"` explicitly**;
  `strip=[...]` is mutually exclusive with `convert=[...]`; `convert_soup(soup)`
  accepts a pre-parsed tree; `<title>` is emitted as plain text (why it's in the
  always-strip list); `lxml` recovers from malformed markup without raising.

## 3. Task-by-task implementation decisions

### Task 1 — Add dependencies ✅

- **Dependency placement:** appended `beautifulsoup4>=4.12`, `lxml>=5.0`,
  `markdownify>=1.0` at the **end** of `[project] dependencies`. The existing list is
  grouped by concern, not alphabetical, and order is functionally irrelevant —
  appending is the minimal, non-disruptive change.
- **Reinstall was a metadata rebuild, not a library install:** all three libraries were
  already in the venv at versions satisfying the floors, so `pip install -e '.[dev]'`
  only rebuilt the editable wheel. No existing package versions were perturbed.
  Verified `local_rag_system.egg-info/requires.txt` picked up the new floors
  (dir is gitignored).
- **Acceptance:** `import bs4, lxml, markdownify` OK; `make test` → **493 passed**.

### Task 2 — Configuration: `html` section ✅

- **Placement mirrors section order everywhere:** `HtmlConfig` class right after
  `ChunkingConfig` in `config.py`; `html:` field right after `chunking:` in `Config`;
  `html:` block right after the `chunking` block in `config.yaml` (documents →
  chunking → html → embedding → qdrant → retrieve).
- **⚠️ Deliberate deviation from the plan's code block:** `HtmlConfig` carries
  `model_config = SettingsConfigDict(extra="ignore")`, which the plan's sketch
  omitted. The plan justified ignoring unknown keys under `html:` by reference to the
  "existing `extra="ignore"`" — but that setting lives on top-level `Config` only and
  does not apply to nested models (verified: pydantic-settings 2.16.3 defaults
  nested `BaseSettings` to `forbid`, which would *raise* on unknown keys). The
  addition is required to satisfy the plan's own acceptance criterion ("unknown keys
  under `html:` are ignored"). Docstring and fields are otherwise verbatim from the
  plan.
- **Tests:** the four plan-mandated `TestHtmlConfig` cases, following repo
  conventions (`tmp_path` + `write_text`). The `from_file` test uses a minimal YAML
  with only the `html:` section (rest falls back to defaults). The unknown-key test
  asserts both that known values load **and** that the bogus key is absent from the
  model (proving *ignored*, not merely untested).
- **Process:** each step was verified in isolation before the next (step 1 against the
  pre-edit `config.yaml` to exercise the defaults path; step 2 with a full regression
  of every other config section; step 3 file-level, then full suite).
- **Acceptance:** `Config().html.strip_tags == []` OK; `make test` → **497 passed**
  (493 + 4 new).

## 4. Status

| Task | Description | State |
|------|-------------|-------|
| 1 | Add dependencies | ✅ done (493 tests green) |
| 2 | Configuration: `html` section | ✅ done (497 tests green) |
| 3 | Data model: `source_type` field | ⬜ pending |
| 4 | `HTMLProcessor` | ⬜ pending |
| 5 | Markdown-aware heading recognition in chunking | ⬜ pending |
| 6 | Qdrant store: `source_type` payload | ⬜ pending |
| 7 | Pipeline: document collection + format dispatch | ⬜ pending |
| 8 | Top-level CLI text | ⬜ pending |
| 9 | Documentation | ⬜ pending |
| 10 | End-to-end verification | ⬜ pending |

Tasks must be done in order; each task's acceptance criteria must be met before
starting the next (per HTML.md).
