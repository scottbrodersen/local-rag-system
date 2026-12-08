# HTML Ingestion — Implementation Plan

Extend the ingest component to accept local **`.html` / `.htm`** files alongside PDFs.
Each HTML file is parsed, stripped of configured elements, converted to Markdown, and
flows through the **existing** `TextSplitter → Embedder → QdrantStore` stages unchanged.

Work through the tasks **in order**; each task's acceptance criteria must be met before
starting the next.

---

## Confirmed decisions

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
| 13 | HTML identity | Each HTML set is identified by the **resolved folder path** of its `documents` entry (e.g. `./data/site_1/*.html` → `/abs/…/data/site_1`), stored in a new `source_root` payload field |
| 14 | HTML entries | HTML is configured via `documents` globs of the shape `<folder>/*.html` (or `<folder>/**\/*.html`); the `*.html` suffix makes the file type explicit (forward-looking for e.g. Markdown). No new option under `html:` |
| 15 | Missing folder | A configured folder that does not exist (or is not a directory) → log a warning, skip the entry |
| 16 | Uncovered HTML | HTML entries that are not folder globs (e.g. a bare `page.html` file) → log a warning, skip |
| 17 | PDF metadata | Unchanged: per-file `file_path` deletion; PDF chunks carry `source_root: ""` |

## Verified library facts (probed against installed versions)

Verified in the project venv: `markdownify 1.2.4`, `beautifulsoup4 4.15.0`, `lxml 6.2.1`.

- `MarkdownConverter.__init__(self, **options)` — options are keyword args merged over
  defaults. There is **no** positional/`options`-dict requirement.
- **`heading_style` defaults to `"underlined"` (SETEXT: `Title\n====`).** We must pass
  `heading_style="ATX"` to get `# Title` lines (required by Task 5's chunking change).
- `strip=[<tag names>]` removes tags during conversion; it is **mutually exclusive**
  with `convert=[...]` (passing both raises `ValueError`). We use `strip` only.
- `convert_soup(soup)` accepts a pre-parsed BeautifulSoup tree — so we can strip in
  BS4 first, then convert.
- Tables convert to Markdown tables; `<a href>` → `[text](href)`; **`<title>` is emitted
  as plain text** (so `title` must be in the always-strip list); `<img>` with
  `strip=["img"]` disappears.
- `lxml` recovers from malformed markup (unclosed tags) without raising.
- BS4: `soup.find_all(tag)` matches tag names case-insensitively for HTML parsed by
  lxml (tag names are lowercased); `soup.find_all(class_=cls)` matches any element whose
  class list contains `cls` (case-sensitive, like CSS); `element.decompose()` removes the
  element **and its subtree**.

## Architecture

```
documents paths (config.yaml / --documents)
        │
        ▼
_collect_document_paths()          ← generalized from _collect_pdf_paths
        │  PDF branch:  .pdf files, dirs, globs (existing semantics)
        │  HTML branch: <folder>/*.html entries → files + source_root map (Task 8)
        │  returns (doc_paths, html_roots)
        ▼
   dispatch by suffix
   ├─ .pdf  → PDFProcessor.extract_text()      (unchanged)
   └─ .html → HTMLProcessor.extract_text()     (new)
        │  read → decode (utf-8 → latin-1) → BS4(lxml)
        │  → always-strip (head,title,script,style,noscript,template)
        │  → config strip_tags / strip_classes (decompose)
        │  → collect h1–h6 headings (post-strip, document order)
        │  → MarkdownConverter(strip=["img"], heading_style="ATX").convert_soup()
        ▼
   list[PageChunk]  (HTML: exactly one, page_number=1, source_type="html",
        │            source_root=<set folder> — assigned by pipeline, Task 8)
        ▼
TextSplitter.split()               ← extended: ATX-heading recognition,
        │                            source_type + source_root passthrough
        ▼
Embedder.embed_texts()             (unchanged)
        ▼
QdrantStore                        ← extended: source_type + source_root in payload
   delete stale: by file_path (PDF) / by source_root (HTML set, once per set)
   upsert_chunks()
```

Data-model note: `source_type` is a **new field with default `"pdf"`** and
`source_root` is a **new field with default `""`** (the resolved folder of the HTML
set — Task 8) on both `PageChunk` and `Chunk`, so every existing call site, test, and
stored PDF chunk keeps working untouched. The retrieve component needs no changes
(payload fields are additive). `file_hash` needs no changes (it hashes file bytes —
works for HTML).

---

## Task 1 — Add dependencies

**Files:** `pyproject.toml`

1. Add to `[project] dependencies`:
   - `beautifulsoup4>=4.12`
   - `lxml>=5.0`
   - `markdownify>=1.0` (API verified against 1.2.4)
2. Reinstall the package so the venv picks them up:
   `.venv/bin/python -m pip install -e '.[dev]'`
   ⚠️ In this environment `.venv/bin/pip` has a stale shebang (points at a different
   project's interpreter) — always use `python -m pip`, not bare `pip`.

**Acceptance:** `.venv/bin/python -c "import bs4, lxml, markdownify"` succeeds;
`make test` still fully green.

---

## Task 2 — Configuration: `html` section

**Files:** `rag_system/config.py`, `config.yaml`, `tests/test_config.py`

1. `config.py` — add a new settings class and wire it into `Config`:
   ```python
   class HtmlConfig(BaseSettings):
       """Settings for HTML document ingestion.

       strip_tags / strip_classes name elements to remove (with their entire
       subtree) before Markdown conversion. Tag names are matched
       case-insensitively (lxml lowercases HTML tags); class names are
       matched case-sensitively, as in CSS. Elements listed in both are
       removed once. Built-in non-content elements (head, title, script,
       style, noscript, template) are always stripped regardless of config.
       """
       strip_tags: list[str] = []
       strip_classes: list[str] = []
   ```
   Add `html: HtmlConfig = HtmlConfig()` to `Config` (sibling of `chunking`).
2. `config.yaml` — add a commented section after `chunking`:
   ```yaml
   # HTML ingestion settings
   html:
     strip_tags: []        # e.g. [nav, footer, aside] — element + subtree removed
     strip_classes: []     # e.g. [breadcrumb, sidebar, ad] — element + subtree removed
   ```
3. `tests/test_config.py` — add `TestHtmlConfig`: defaults are empty lists; values load
   from constructor kwargs; a YAML file with an `html:` section loads through
   `Config.from_file`; unknown keys under `html:` are ignored (existing `extra="ignore"`).

**Acceptance:** `Config().html.strip_tags == []`; new config tests pass; `make test` green.

---

## Task 3 — Data model: `source_type` + `source_root` fields

**Files:** `rag_system/ingest/chunking/models.py`, `rag_system/ingest/chunking/text_splitter.py`,
`tests/test_ingest/test_text_splitter.py`

1. `models.py` — append defaulted fields to both dataclasses (defaults keep all
   existing construction and tests valid):
   - `PageChunk.source_type: str = "pdf"` / `Chunk.source_type: str = "pdf"`
   - `PageChunk.source_root: str = ""` / `Chunk.source_root: str = ""` — the resolved
     folder of the HTML set the file belongs to (Task 8); `""` for PDFs and for any
     page the pipeline does not assign.
2. `text_splitter.py` — propagate both values:
   - `TextSplitter.split()`: extend the per-page items tuple with `page.source_type`
     and `page.source_root`.
   - `_finalize_chunks()`: set `Chunk.source_type` / `Chunk.source_root` from the item.
   - `_build_chunks()` (used by `split_single_page`): set both from the page.
3. Tests — add to `test_text_splitter.py`: a `PageChunk` with `source_type="html"` and
   `source_root="/abs/site_1"` yields chunks carrying both (via both `split()` and
   `split_single_page`); a page without the fields yields `"pdf"` / `""`.

**Acceptance:** all pre-existing splitter tests pass unchanged; new propagation tests pass.

---

## Task 4 — `HTMLProcessor`

**Files (new):** `rag_system/ingest/chunking/html_processor.py`,
`tests/test_ingest/test_html_processor.py`

Mirror the `PDFProcessor` contract: `extract_text(file_path) -> list[PageChunk]`.

1. **Constructor** — `HTMLProcessor(strip_tags: Sequence[str] = (), strip_classes: Sequence[str] = ())`.
2. **`extract_text(file_path)`** — steps, in this exact order:
   1. `os.path.isfile(file_path)` → raise `FileNotFoundError(f"HTML file not found: {file_path}")`
      (mirrors `PDFProcessor`).
   2. Read raw bytes; decode **utf-8**, falling back to **latin-1** on
      `UnicodeDecodeError` (latin-1 never fails).
   3. Parse: `soup = BeautifulSoup(text, "lxml")` — lenient by design (decision 8).
   4. **Always-strip** (before anything else): decompose every
      `head, title, script, style, noscript, template` element.
      (`title` would otherwise be emitted as stray text by markdownify; `head` covers
      meta/link in the common case; the individual entries catch body-level scripts/styles.)
   5. **Config strip** (decision 9): for each tag in `strip_tags`,
      `for el in soup.find_all(tag): el.decompose()`; for each class in `strip_classes`,
      `for el in soup.find_all(class_=cls): el.decompose()`.
   6. **Headings** (post-strip, so stripped headings are excluded):
      `[h.get_text(" ", strip=True) for h in soup.find_all(re.compile(r"^h[1-6]$"))]`,
      document order, skip empty strings, **no de-duplication** (repeated section names
      are real structure; unlike PDFs there are no running headers).
   7. **Convert**: `MarkdownConverter(strip=["img"], heading_style="ATX").convert_soup(soup)`
      (images per decision 7; ATX per verified-facts note).
   8. Return a **single** `PageChunk(file_path=file_path, page_number=1, text=<markdown>,
      headings=<headings>, source_type="html")` (decision 5). An empty/whitespace-only
      source yields one page with empty text and no headings (mirrors the empty-PDF
      behaviour; the splitter then produces no chunks and the pipeline warns).
   9. **`source_root` is not set here** — the pipeline assigns it per set after
      extraction (Task 8); the returned page carries the `""` default.
3. **Unit tests** (`test_html_processor.py`, fixtures as temp `.html` files, following
   the `test_pdf_processor.py` style):
   - Basics: returns exactly one `PageChunk`; `page_number == 1`; `source_type == "html"`;
     `file_path` stored.
   - Markdown: `h1/h2/h3` → `#`/`##`/`###` lines; `<a href>` → `[text](href)`; `<img>`
     absent from output; `<table>` → Markdown table rows.
   - `strip_tags`: a `<nav>` (and its child links) is gone from the output.
   - `strip_classes`: an element with the configured class (and its subtree) is gone.
   - Always-strip: content of `script`/`style`/`title` never appears in the output.
   - Headings: `h1`–`h6` collected in document order as plain text; inline markup inside
     a heading (e.g. `<h2>Chapter <em>One</em></h2>`) flattens to `Chapter One`.
   - Errors: missing file raises `FileNotFoundError` (message matches "not found").
   - Leniency: malformed HTML (unclosed `<div>`/`<p>`) parses without raising and yields
     the recoverable text.
   - Empty file → one page, `text == ""`, `headings == []`.
   - Encoding: latin-1 bytes (e.g. `café` in latin-1) decode via the fallback.

**Acceptance:** all new tests pass; `make test` green.

---

## Task 5 — Markdown-aware heading recognition in chunking

**Files:** `rag_system/ingest/chunking/text_splitter.py`, `tests/test_ingest/test_text_splitter.py`

The `heading_aware` strategy detects heading lines by prefix-matching the raw line
against processor-provided known headings. HTML chunks contain **ATX** lines
(`# Chapter 1`), which the current matcher misses (the `#` prefix breaks the prefix
match), and headings with inline markup render as e.g.
`## Chapter *One*: [Links](/x)` while the known heading is the plain text
`Chapter One: Links`.

1. Add a module-level `_ATX_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")`.
2. Add a static helper `_normalize_markdown_line(s) -> str`: strip a leading `#{1,6}`
   marker run, rewrite `[text](url)` → `text`, drop `*` and `_` emphasis markers,
   collapse whitespace.
3. Extend `HeadingAwareStrategy._is_heading_line(line, known_headings)` with a third
   rule: the line matches `_ATX_HEADING_RE` **and** its normalized remainder
   prefix-matches a known heading (same `h[:40]` prefix rule as the existing check).
   - **Deliberate guard:** an ATX line only counts when it matches a
     processor-provided known heading. This means a literal `# comment` line inside
     PDF body text (shell prompts, embedded Markdown) is **not** misdetected as a
     heading, while every HTML h1–h6 line (the processor lists them all) is.
   - Existing rules (known-heading prefix match, `HEADING_MARKERS` regexes) are
     unchanged, so PDF behaviour is byte-identical.
4. Tests:
   - Markdown text with `# H1` / `## H2` lines and matching known headings → sections
     split at those boundaries; emitted chunks begin with the heading line.
   - An ATX line **not** in the known headings → not a section boundary.
   - Inline-markup heading: known `Chapter One: Links` + line
     `## Chapter *One*: [Links](/x)` → recognized (normalization path).
   - PDF-style text containing a literal `# comment` line with no matching known
     heading → not treated as a heading (regression guard for PDFs).

**Acceptance:** new tests pass; every pre-existing splitter test still passes.

---

## Task 6 — Qdrant store: `source_type` + `source_root` payload, deletion by `source_root`

**Files:** `rag_system/ingest/storage/qdrant_store.py`, `tests/test_ingest/test_qdrant_store.py`

1. `_chunk_to_payload()`: add `"source_type": chunk.source_type` and
   `"source_root": chunk.source_root`.
2. `_PAYLOAD_SCHEMA`: add `"source_type": PayloadSchemaType.KEYWORD` and
   `"source_root": PayloadSchemaType.KEYWORD` (indexed for new collections).
3. `create_or_load_collection()` **reuse branch** (collection already exists): best-effort
   migration — read `self._client.get_collection(...).config.payload_schema`; for each
   of `source_type`, `source_root` that is absent, create the keyword index with the
   existing warning-suppression pattern. A failure here is logged at WARNING and
   **non-fatal** (payload values are stored regardless; local-Qdrant payload indexes
   are advisory — the existing code already documents this).
4. **New `delete_chunks_by_source_root(source_root: str) -> int`** — mirrors
   `delete_chunks_by_file_path` with
   `FieldCondition(key="source_root", match=MatchValue(value=source_root))` (same
   count-delta/clamp pattern). **Guard: an empty `source_root` returns 0 without
   deleting** — PDF chunks store `source_root: ""`, so an empty match would wipe every
   PDF chunk.
5. Tests:
   - Payload of an upserted chunk includes `source_type` (`"pdf"` default; `"html"` when
     set) and `source_root` (`""` default; the folder when set).
   - `_PAYLOAD_SCHEMA` includes both fields → `create_payload_index` called for each on
     fresh collection creation.
   - Existing-collection path: mocked `get_collection` with a payload schema lacking
     either field → index creation attempted; with both present → not attempted; a
     raised exception during creation → swallowed (no propagation).
   - `delete_chunks_by_source_root`: deletes all chunks of one root and leaves other
     roots' chunks intact; no match → 0; **empty string → 0 and nothing deleted** (PDF
     chunks with `source_root: ""` survive); concurrent-writes clamping case (mirror the
     existing `file_path` test).

**Acceptance:** pre-existing store tests pass unchanged; new tests pass; `make test` green.

---

## Task 7 — Pipeline: document collection + format dispatch

**Files:** `rag_system/ingest/pipeline.py`, `tests/test_ingest/test_main.py`

1. **Path collection** — rename `_collect_pdf_paths` → `_collect_document_paths`;
   return `(doc_paths: list[str], html_roots: dict[str, str])` — the sorted,
   de-duplicated document paths (existing semantics) plus a map from each collected
   HTML file to its entry's resolved folder (the set identity used by Task 8). Entry
   handling:
   - **HTML entries** (new): a glob entry of the shape `<folder>/*.html` or
     `<folder>/**\/*.html` (`<folder>` a plain path with no glob magic; possibly empty
     → the CWD). Validate the folder: if it does not exist or is not a directory, log
     a warning (`"HTML folder not found, skipping: <entry>"`) and skip the entry
     (decision 15). Expand the glob with the existing `glob.glob(..., recursive=True)`
     machinery; each matched file is added to `doc_paths` and mapped in `html_roots`
     to `str(Path(folder).resolve())`.
   - **PDF entries** (existing semantics, unchanged): plain files, directories
     (recursive `*.pdf`), and `*.pdf` globs; the `.pdf` suffix test applies to this
     branch only. Directory entries collect **PDFs only**.
   - **Bare HTML file entries** (e.g. `./data/site_1/page.html`, no glob): log a
     warning (`"HTML entries must be folder globs (e.g. ./data/site_1/*.html); skipping:
     <entry>"`) and skip (decision 16; see Open question 2).
   - **Other glob shapes** (e.g. `*.txt`, `*/site/*.html`): ignored, as today; a
     `*.htm`-shaped entry additionally logs a warning (Open question 1).
2. **`run_pipeline()`**:
   - Use the generalized collector; log `"Found %d document(s) to process"`; the
     empty case warns `"No documents found. Add PDFs to ./data/ or configure HTML
     folder globs (e.g. ./data/site_1/*.html) in config.yaml"`.
   - Instantiate both processors once, before the loop:
     `PDFProcessor(heading_size_ratio=...)` (unchanged) and
     `HTMLProcessor(strip_tags=config.html.strip_tags, strip_classes=config.html.strip_classes)`;
     dispatch per file on `Path(file_path).suffix.lower()` via a
     `{".pdf": pdf_processor, ".html": html_processor}` map (`.htm` files are not
     collected until Open question 1 is resolved).
   - Extraction error handling: PDF keeps its current exception tuple
     (`FileNotFoundError, ValueError, PDFException, PdfminerException`); the HTML path
     catches `(FileNotFoundError, ValueError, OSError)` (lxml parsing is lenient and
     decoding falls back internally, so these are the realistic failures). Both record
     `{"file", "error"}` and continue — unchanged pattern.
   - `source_root` assignment and set-based stale-chunk deletion: per **Task 8**.
   - Summary wording: `total_pages` counts HTML documents as 1 page each; update log
     lines that say "PDF" to be format-neutral.
3. **CLI text** — `parse_args`: parser description →
   `"RAG Chunking Pipeline — ingest PDFs and HTML documents into Qdrant"`
   (**keep the `"RAG Chunking Pipeline"` substring** — `tests/test_main.py` asserts it);
   `--documents` help → `"Override document paths from config.yaml (PDF files/dirs/globs; HTML as folder globs like ./data/site_1/*.html)"`.
4. **Tests** (`test_main.py`):
   - Rename the import and `TestCollectPdfPaths` → `TestCollectDocumentPaths`; keep all
     existing PDF cases (updated to unpack the new tuple return); add: a
     `./data/site_1/*.html` entry collects the folder's HTML files and maps them to the
     resolved folder; a recursive `<folder>/**/*.html` entry maps to the same folder;
     a missing folder → warning + skip (no paths); a bare `page.html` entry → warning +
     skip; a `*.txt` glob → ignored; a directory entry collects PDFs only (HTML files
     under it are not collected); sorted + de-duplicated output.
   - Pipeline: an HTML document end-to-end with mocked `HTMLProcessor`/`TextSplitter`/
     `Embedder`/`QdrantStore` (mirror the existing PDF success test); a mixed
     `.pdf` + `.html` run calls each processor for exactly its own files; an HTML
     extraction failure is recorded in `errors` and the run continues to the next file.
     (Set/deletion behaviour is tested in Task 8.)

**Acceptance:** full `make test` green.

---

## Task 8 — HTML source sets: `source_root` metadata and set-based stale-chunk deletion

**Why file names don't work.** The PDF flow deletes a file's stale chunks by
`file_path` (`QdrantStore.delete_chunks_by_file_path`) before re-upserting — fine
because a PDF keeps its name. A generated HTML site is a *set* of files whose names
can change between builds (regenerated slugs, renumbered pages, pages added or
removed). Per-file `file_path` deletion cannot see chunks from renamed or removed
files — they become orphans that pollute retrieval. HTML sets therefore need an
identity that is stable across rebuilds.

**The metadata (decided).** The identity of an HTML set is the **resolved absolute
folder path** taken from the `documents` entry that produced the set's files:

- `documents: [./data/site_1/*.html, ./data/site_2/*.html]` → two sets with
  `source_root` `/abs/…/data/site_1` and `/abs/…/data/site_2`.
- The folder is the entry's plain path prefix (everything before the first `*`),
  normalized with `Path.resolve()` — so equivalent spellings (`./data/site_1/*.html`,
  `data/site_1/*.html`, an absolute path) yield the same identity.
- The value is stored in a new payload field **`source_root`** on every chunk of the
  set (Tasks 3 and 6). PDF chunks carry `source_root: ""`.

Properties:
- **Reproducible** — derived only from the user's `documents` entry + `Path.resolve()`;
  never from file names, contents, or timestamps. The same entry yields the same
  `source_root` on every run, so a re-ingest always finds (and removes) the previous
  run's chunks.
- **Stable across rebuilds** — the build output folder does not change when individual
  page names do.
- **Unique per set** — each distinct resolved folder is exactly one set; two entries
  resolving to the same folder are the same set (deduped).
- **User-controlled** — it is the user's responsibility to point the entry at the right
  folder; the pipeline does not guess.

**Set formation** (`pipeline.py`, new helper
`_group_html_sets(paths, html_roots) -> list[HtmlSet]`):

1. The collector (Task 7) returns, alongside the document paths, `html_roots:
   dict[str, str]` mapping each collected HTML file to its entry's resolved folder.
2. Group the collected HTML files by that folder; each group is a set:
   `@dataclass(frozen=True) class HtmlSet: root: str; files: list[str]` (files sorted).
3. Sets are processed in the order of their first file in the sorted document list;
   within a set, files are processed in sorted order. PDF files remain individual
   units (unchanged flow).

**`source_root` assignment.** After `HTMLProcessor.extract_text(file_path)` returns,
the pipeline sets `page.source_root = html_roots[file_path]` on each page (the
processor contract is unchanged — Task 4; `PageChunk.source_root` defaults to `""`).
The splitter propagates it to `Chunk.source_root` (Task 3) and the store writes it to
the payload (Task 6).

**Stale-chunk deletion (redesigned for HTML).** The pipeline loop is restructured
around *units*:

- **PDF unit** (one file): unchanged — `delete_chunks_by_file_path(file_path)`
  immediately before the file's upsert.
- **HTML set unit** (one folder): `store.delete_chunks_by_source_root(set.root)`
  (Task 6) **once**, immediately before the set's **first** upsert; the set's
  remaining files upsert without further deletion.
- **Safety invariant:** a set's old chunks are deleted only when the set is actually
  about to upsert at least one new chunk. A set whose files all fail
  extraction/splitting/embedding (or produce no chunks) leaves its existing chunks
  untouched — deleting first and then failing would wipe the set with no replacement.
- Renamed files fall out naturally: old chunks (old `file_path`, old content-hash
  chunk IDs) are removed by the set deletion; new chunks get new IDs and the same
  `source_root`.

Log: `"  Removed %d stale chunk(s) for HTML set '%s'"` (mirrors the existing PDF line).

**Files:** `rag_system/ingest/pipeline.py`, `tests/test_ingest/test_main.py`
(store-level deletion tests live with Task 6).

**Tests** (`test_main.py`, mocked components in the existing `TestRunPipeline` style):
- `_group_html_sets`: files from two entries with the same resolved folder → one set;
  distinct folders → distinct sets; set order follows the sorted path list; no HTML
  files → no sets.
- An HTML set with 2 files → `delete_chunks_by_source_root` called exactly once, with
  the resolved folder, before the set's first `upsert_chunks`; every upserted chunk
  carries `source_root` equal to the folder.
- A PDF in the same run → `delete_chunks_by_file_path` called for it;
  `delete_chunks_by_source_root` never called with `""`.
- A set whose single file fails extraction → `delete_chunks_by_source_root` **not**
  called (safety invariant); the error is recorded in `errors`.
- A set with one good file and one failing file → deletion happens once (before the
  good file's upsert); the run continues to the next unit.

**Acceptance:** all new tests pass; `make test` green; the rename scenario of Task 11
passes (re-ingest removes exactly the previous run's chunks).

---

## Task 9 — Top-level CLI text

**Files:** `main.py`, `tests/test_main.py` (verify only)

1. `COMMAND_DESCRIPTIONS["ingest"]` → `"Chunk PDFs and HTML documents and store them in Qdrant"`;
   update the `USAGE` block's ingest line to match.
2. Verify `tests/test_main.py` — it asserts only on the command names and the
   `"RAG Chunking Pipeline"` substring, so no test edits are expected; run it to confirm.

**Acceptance:** `python main.py --help` and `python main.py ingest --help` show the new
text; `make test` green.

---

## Task 10 — Documentation

**Files:** `README.md`, `rag_system/ingest/README.md`, `config.yaml`

1. **Root `README.md`**:
   - Intro bullet: ingest reads PDF **and HTML** documents.
   - Mermaid ingest subgraph: add the HTML branch
     (`HTML files → HTMLProcessor: strip by tag/class → Markdown`).
   - `ingest` options table: `--documents` description mentions PDFs and HTML folder
     globs.
   - Examples: add `python main.py ingest --documents ./data/site_1/*.html`.
   - Configuration section table: add the `html` row (strip tags/classes for HTML).
   - **New "HTML sets and re-ingest" paragraph:** HTML is configured as folder globs
     (`./data/site_1/*.html`); the resolved folder is the set's identity
     (`source_root` payload field); re-ingesting the entry removes the set's old
     chunks first, so renamed or removed pages leave no orphans; a missing folder or
     a non-glob HTML entry is skipped with a warning.
2. **`config.yaml`**: add a commented example under `documents`:
   `# - ./data/site_1/*.html   # HTML set: <folder>/*.html — the folder is the set's identity`.
3. **`rag_system/ingest/README.md`**:
   - Overview stage table: add an `HTMLProcessor` row (BeautifulSoup + lxml + markdownify).
   - Workflow diagram: mirror the root diagram's HTML branch.
   - Pipeline details: document discovery covers `.pdf` files/dirs/globs and HTML
     folder globs; add an "HTML extraction" paragraph (decode fallback → lenient parse
     → always-strip → config strip → h1–h6 headings → ATX Markdown, one page per file)
     and a "source sets" paragraph (folder identity, `source_root`, set-based stale
     deletion, safety invariant).
   - Full configuration reference: add the `html` section (YAML sample + parameter
     table with the tag/class matching semantics) and document the `documents` HTML
     entry shapes (`<folder>/*.html`, `<folder>/**\/*.html`).
   - Project structure: add `html_processor.py`.
   - Error handling: HTML entries (lenient parse, `FileNotFoundError`, encoding
     fallback, empty file → no chunks warning, missing folder → skip, bare file entry
     → skip).

**Acceptance:** docs describe the implemented behaviour exactly (no drift).

---

## Task 11 — End-to-end verification

1. `make test` — full suite green.
2. **Manual smoke test** (requires the embedding server: `make server`):
   - Create `data/site_1/sample.html` with h1/h2 headings, a `<nav>`, a classed
     `<div class="sidebar">`, a link, an image, a table, and a `<script>` block.
   - `python main.py ingest --documents ./data/site_1/*.html -v`
     → expect: 1 page extracted, chunks created, upsert logged, no errors.
   - Run the same command a second time → expect `Removed N stale chunk(s) for HTML
     set '<resolved data/site_1>'` (set-based re-ingest idempotency, Task 8).
   - **Rename scenario (the core use case):** rename `sample.html` → `renamed.html`
     (changing its content) and re-run the same command → expect: the old
     `sample.html` chunks are gone (no orphans), the `renamed.html` chunks are
     present, and the collection's point count equals the current files' chunk count.
   - `python main.py retrieve` → ask a question only the HTML content answers; expect a
     grounded, cited answer.
   - Spot-check the stored payload (e.g. a quick `QdrantStore.query_dense` or
     `scroll`): HTML chunks show `source_type: "html"` and
     `source_root: <resolved data/site_1>`; PDF chunks show `source_type: "pdf"` and
     `source_root: ""`.
3. **PDF regression:** re-ingest `./data/developing_custom_qpacs.pdf` and confirm the
   PDF path is unchanged (same chunk counts as before this work, `source_type: "pdf"`,
   deletion still by `file_path`).

---

## Risks & notes

- **Existing Qdrant collections:** the new `source_type` / `source_root` payload
  fields store fine in existing collections (payloads are untyped); only the keyword
  indexes are new, and they are applied best-effort (Task 6.3). No data migration is
  required.
- **HTML set deletion is all-or-nothing per set:** when a set re-ingests, its old
  chunks are removed before the new ones land; a mid-set failure (e.g. the embedding
  server dies) can leave the set partially populated. This is the same risk class the
  PDF path already accepts per file; the safety invariant (Task 8) prevents deletion
  when the set produces no upserts at all.
- **`source_root` is a resolved absolute path:** stable across runs on the same
  machine, but not portable — moving the `qdrant_data` directory to another machine or
  path breaks the match on re-ingest (Open question 4).
- **`heading_aware` on HTML** depends on Task 5; if it is deferred, HTML still ingests
  but oversized sections fall back to size-based splitting (headings still appear in
  chunk text, just not as section boundaries).
- **Version floors:** `markdownify>=1.0` — the `**options` API and `convert_soup` were
  verified on 1.2.4; do not lower the floor without re-verifying.
- **Environment:** `.venv/bin/pip` has a stale shebang in this checkout — use
  `python -m pip` (Task 1).
- **Out of scope (future):** URL fetching, per-document strip overrides, keeping images,
  other formats (`.xhtml`, `.mhtml`).

---

## Open questions (decisions deferred)

1. **`.htm` files.** HTML entries must end in `*.html` (decision 14). Whether to also
   accept `*.htm` entries — and whether `*.htm` files under a set's folder should be
   ingested — is undecided. Current plan: `*.htm` entries and files are not collected
   (a `*.htm` glob is ignored, with a warning).
2. **Bare HTML file entries.** `./data/site_1/page.html` (no glob) is currently skipped
   with a warning (decision 16). Alternative: infer the set from the file's parent
   folder and accept the file (assigning it to the configured set whose folder contains
   it). Undecided.
3. **Stray HTML under a PDF-only entry.** A directory entry (e.g. `./data`) collects
   PDFs only; HTML files underneath are silently not collected. Whether to scan such
   directories and warn about the uncovered HTML is undecided (a warning requires an
   extra recursive scan per directory entry).
4. **Portability of `source_root`.** The resolved absolute path is stable across runs
   on the same machine but not across machines or directory moves (old chunks would not
   be matched on re-ingest after a move). Presumed acceptable for a local system; flag
   if the `qdrant_data` directory is ever relocated.
5. **Citations.** Retrieve shows per-file `file_path` citations (unchanged). Whether
   answers should also surface the set's folder (e.g. `[Source: site_1/about.html]`)
   is undecided.
6. **Recursive entries.** The plan accepts both `<folder>/*.html` and
   `<folder>/**\/*.html` (same `source_root`). If only flat folders are wanted, drop
   the recursive shape.
