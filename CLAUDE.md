# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project overview

**RAG-DocQA** — a Retrieval-Augmented Generation system that ingests documents (PDF, TXT, Markdown) and answers questions about them accurately, with citations to source and page.

The project is built in two phases:

| Phase | Goal | Status |
|---|---|---|
| **1 — Simple RAG** | Hand-rolled, readable pipeline: load → chunk → embed → store → retrieve → generate. CLI interface. Eval harness for a baseline. | ✅ Pipeline complete (ingest → retrieve → generate, CLI, retrieval + answer eval). Now: tuning against the eval |
| **2 — Production grade** | Hybrid search (BM25 + vector), cross-encoder reranking, better PDF parsing (tables/OCR), FastAPI service, streaming, observability, Docker, eval in CI. | ⏳ Planned |

**Fully local by design.** All inference runs on-device through Ollama — no paid APIs, no API keys. Do not introduce hosted LLM/embedding providers or orchestration frameworks (LangChain, LlamaIndex) without asking the user first.

## Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.12 (uv-managed) | `requires-python = ">=3.11,<3.13"`. System Python is 3.15 — too new for chromadb/pymupdf wheels; never use it. |
| Package manager | `uv` | Installed at `~/.local/bin/uv` |
| LLM | Ollama `qwen2.5:7b-instruct` | ~4.7 GB, runs fine on the 16 GB M-series Mac |
| Embeddings | Ollama `nomic-embed-text` | 768-dim |
| Vector store | ChromaDB (persistent, local) | Stored in `data/chroma/`; cosine distance |
| PDF parsing | PyMuPDF | `import pymupdf` — **not** `import fitz` (deprecated, emits FutureWarning) |
| Config | pydantic-settings | Env vars prefixed `RAG_`, loaded from `.env` |
| CLI | typer + rich | Entry point `rag = "rag.cli:app"` |
| Dev | pytest, ruff | |

## Commands

```bash
# One-time: make uv available (if ~/.zshrc doesn't already do this)
export PATH="$HOME/.local/bin:$PATH"

uv sync                                  # install / update dependencies
uv add <pkg>                             # add a runtime dependency
uv add --group dev <pkg>                 # add a dev dependency

uv run pytest                            # run all tests
uv run pytest tests/test_chunking.py -k overlap   # run a single test
uv run ruff check . && uv run ruff format .       # lint + format

# Ollama (server is started by the Ollama menu-bar app)
ollama list                              # confirm models are present
ollama pull qwen2.5:7b-instruct          # re-pull if missing
ollama pull nomic-embed-text

# Application
uv run rag ingest                        # incremental: only new/changed files re-embedded
uv run rag ingest --rebuild              # required after changing chunk settings or embed model
uv run rag ask "question"                # streamed answer + [n] citations
uv run rag ask "question" --show-context # also show retrieved passages, scores, which were cited
uv run rag status                        # what's indexed + active config

# Evaluation
uv run python eval/run_eval.py --save              # retrieval: hit@k, MRR (seconds)
uv run python eval/run_answer_eval.py --save       # answers: all 51 questions (~12 min)
uv run python eval/run_answer_eval.py --only rec-01,mul-02   # quick subset
```

## Project structure

```
RAG-DocQA/
├── CLAUDE.md
├── pyproject.toml          # deps, ruff + pytest config
├── uv.lock                 # pinned versions — commit it
├── .env / .env.example     # runtime config (.env is gitignored)
├── data/
│   ├── raw/                # input documents (gitignored)
│   └── chroma/             # persisted vector DB (gitignored)
├── src/rag/
│   ├── models.py           # Document + Chunk dataclasses (shared types)  ✅
│   ├── config.py           # Settings (pydantic-settings)                ✅
│   ├── loaders.py          # load_document / load_directory → Document(s) ✅
│   ├── chunking.py         # recursive splitter with overlap; md-aware    ✅
│   ├── embeddings.py       # Embedder protocol + OllamaEmbedder          ✅
│   ├── store.py            # VectorStore protocol + ChromaStore          ✅
│   ├── retriever.py        # question → top-k chunks; off-topic floor        ✅
│   ├── prompts.py          # system prompt, numbered context, citation parse ✅
│   ├── generator.py        # LLM protocol + OllamaLLM (streaming)          ✅
│   ├── pipeline.py         # incremental ingest() and ask()                ✅
│   ├── evaluation.py       # deterministic answer grading (key facts)      ✅
│   └── cli.py              # typer app: ingest, ask, status               ✅
├── eval/
│   ├── qa_set.jsonl        # 51 Q/A items with verified evidence quotes         ✅
│   ├── run_eval.py         # retrieval eval: hit@k, MRR, threshold calibration  ✅
│   ├── run_answer_eval.py  # end-to-end answer eval (slow: ~15s/question)        ✅
│   └── results/            # saved runs (retrieval-<timestamp>.json) — commit baselines
└── tests/
```

Files marked ✅ exist; the rest are **planned, not yet written**.

### Loaders (implemented)

- `load_document(path, base_dir=None) -> list[Document]` — raises `LoaderError` on any failure.
- `load_directory(dir) -> LoadReport` (`documents`, `loaded_files`, `skipped: {source: reason}`) — recursive, sorted, skips hidden files; one bad file never aborts the batch.
- PDF → one `Document` per non-empty page (`page` is 1-indexed; blank pages skipped without renumbering). Rejects encrypted, corrupt, and zero-text (scanned) PDFs.
- TXT/MD → one `Document` per file, `page=None`. Markdown headings left intact for the chunker. Encoding: UTF-8 (BOM stripped), fallback cp1252.
- `clean_text` normalizes whitespace but **preserves blank-line paragraph breaks** (the chunker splits on them); PDFs are also de-hyphenated.
- `source` is the path relative to the ingest root (e.g. `reports/q3.pdf`); `doc_hash` is sha256 of file bytes.
- `Document.metadata()` omits `page` when None — Chroma rejects None metadata values.

### Chunker (implemented)

- `split_text(text, size, overlap) -> list[str]`, `chunk_document(doc, ...)`, `chunk_documents(docs, ...) -> list[Chunk]`.
- Recursive split on the coarsest boundary that fits: paragraph → line → sentence → word → hard cut (only for a single token longer than `chunk_size`). Pieces are then greedily merged up to `chunk_size`.
- Overlap: **only when a chunk boundary falls inside a paragraph**, the next chunk starts with ≤ `chunk_overlap` chars from the end of the previous one, aligned to the coarsest boundary in that window — never mid-word. Boundaries at blank-line paragraph breaks get **no** overlap: nothing was cut, and overlap there carried orphaned lines of the previous list entry (one provider's "Accepting new patients: No" atop the next provider's chunk), which caused wrong attributions (prv-03). Retrieval MRR 0.712 → 0.724.
- Chunks never cross `Document` boundaries → a PDF chunk always maps to one page.
- Markdown: split into sections on headings first (ignores `#` inside fenced code); each chunk gets `heading_path` like `"Guide > Install > macOS"`.
- Plain text (`text_sections`): rule lines (`= # - * ~ _` ×5+) form headings — **banner** (rule / title / rule) or **underline** (title / `===` or `---`, title must follow a blank line). Nesting = order styles first appear (reStructuredText convention). Stray divider rules are dropped from chunk text. Titles > 120 chars are prose, not headings. A rule that opens a banner is never treated as an underline.
- PDFs: no heading detection (one section per page).
- **Section identity (`section_lead`)**: for .txt/.md sections about a single entity, the opening `Key: value` lines (max 2, e.g. `Member ID: M100234 | Subscriber: Priya Natarajan`) are attached as `Chunk.section_context` to **continuation** chunks that don't already contain them. No lead when: an opening key repeats in the section (a list, e.g. provider directory), values are sentences (>80 chars or end with `.`, e.g. glossary), or the section doesn't open with key-value lines. Never applied to PDFs. On the Bayview docs: 8 member records + 14 departments get a lead; 22 chunks carry context.
- `Chunk.text` = raw content (shown to LLM/citations); `Chunk.text_for_embedding` = `heading_path + section_context + text` — **embed this one**, not `.text`. `RetrievedChunk.section_context` exposes it for the prompt (the LLM needs to know whose record a claims chunk belongs to).
- `chunk_id` = `{sha1(source)[:8]}-{doc_hash[:12]}-p{page}-c{index}`: deterministic and unique across files/pages. When a file changes, delete its old chunks by `source` before upserting — otherwise stale higher-index chunks linger.
- Sizes are in **characters**, not tokens (800 chars ≈ 200 tokens; far under nomic-embed-text's limit).

### Embeddings (implemented)

- `Embedder` protocol: `embed_documents(texts)` / `embed_query(text)` — kept separate because nomic-embed-text needs task prefixes (`search_document: ` / `search_query: `). Measured on the Bayview docs: prefixes raised hit@5 from 4/7 to 5/7. Never embed queries with `embed_documents`.
- `OllamaEmbedder` batches (default 32) and converts connection / missing-model failures into `EmbeddingError` with an actionable hint.
- Indexing all 228 chunks takes ~6s on this Mac.

### Vector store (implemented)

- `ChromaStore(path, collection, embed_model)`: cosine space, `embedding_function=None` (we always pass vectors; prevents Chroma downloading its default model).
- Collection metadata records `embed_model`; opening with a different model raises `StoreError` → call `reset()` and re-index.
- `upsert` stores `chunk.text` as the document and `chunk.metadata()`; embeddings must come from `chunk.text_for_embedding`.
- `query()` returns `RetrievedChunk` with `score = 1 - cosine_distance` (similarity; higher is better) and a `.citation` string.
- `delete_source(source)` + `indexed_sources() -> {source: doc_hash}` support incremental re-ingest.

## Evaluation

`eval/qa_set.jsonl` — 51 items (one JSON object per line), **the source of truth; edit it directly**:

```json
{"id": "rec-01", "category": "member_record", "question": "...", "answer": "reference answer",
 "key_facts": ["1,360"], "evidence": [{"source": "bayview_member_policy_records.txt", "page": null, "quote": "exact substring"}],
 "answerable": true}
```

- Categories: fact_lookup 15, policy_rule 11, member_record 8, table_lookup 7, multi_doc 4, calculation 1, unanswerable 5.
- `evidence.quote` must be an exact substring of the **extracted** text (PDF tables are scrambled — copy from loader output, not the PDF). `page` is 1-indexed for PDFs, `null` for TXT.
- `key_facts` must appear in `answer`; used for automatic answer grading — match on word boundaries, numbers with `$`/`,` normalized. Avoid weak facts like "not"/"yes".
- `tests/test_eval_set.py` verifies every quote exists on its page **and** survives chunking with current settings. If you change chunking and this fails, a quote got split — fix the quote, not the test.
- Retrieval hit@k = **all** evidence quotes found in top-k chunks from the cited sources.

### Results history (chunk 800/150, nomic-embed-text, top_k 5, no reranker)

| Change | hit@1 | hit@3 | hit@5 | hit@10 | MRR | member_record hit@1 / @5 |
|---|---|---|---|---|---|---|
| Baseline | 54% | 74% | 85% | 91% | 0.662 | 38% / 62% |
| + section identity context | **61%** | **78%** | **87%** | **93%** | **0.712** | **75% / 75%** |

Current by category hit@5: fact_lookup 100%, policy_rule 100%, calculation 100%, table_lookup 86%, member_record 75%, multi_doc 25%.

### Answer quality history (`run_answer_eval.py`, qwen2.5:7b, top_k 8)

| Change | Correct | Answerable | Unanswerable refused | Hedged | False refusal | Wrong | table_lookup |
|---|---|---|---|---|---|---|---|
| Baseline prompt v1 (re-graded) | 39/51 (76%) | 34/46 | 5/5 | 1 | 6 | 5 | 57% |
| Prompt v2: no hedging + completeness (+ table hint) | 40/51 (78%) | 35/46 | 5/5 | 0 | 4 | 7 | 29% |
| Prompt v3 (table hint removed) + paragraph-aware overlap | 42/51 (82%) | 37/46 | 5/5 | 0 | 4 | 5 | 57% |
| Prompt v4a: "health insurance member-services assistant" role (rejected) | 40/51 (78%) | 35/46 | 5/5 | 0 | 4 | 7 | 57% |
| Prompt v4: "customer support assistant" role + "own plan, not industry practice" (current) | 41/51 (80%) | 36/46 | 5/5 | 0 | 4 | 6 | 57% |

Remaining failures (v4): PDF tables misread or unreadable (med-05, den-02, vis-03, med-03 acupuncture); incomplete answer (vis-02 "15%"); member-ID questions not retrieved (rec-01, rec-08); wrong plan's copay applied (mul-01: says $30, Priya's Value Silver HMO is $70 — consistent across 3 runs). v4 fixed pol-07 (5/5 runs). Flaky under every prompt, count as noise: dep-03 (mixes regular Mon–Fri days into the Oct–Mar seven-day hours), dep-05, rec-04 (double-subtracts the $625 banding payment). Zero hallucinated answers to unanswerable questions in every run.

**Similarity threshold cannot detect unanswerable questions:** unanswerable top-1 scores (median 0.745, max 0.762) overlap answerable ones (min 0.608, median 0.758) — on-topic-but-unanswerable questions look relevant. Do not rely on `RAG_MIN_SIMILARITY` for refusal; use it only as a low floor for clearly off-topic input. Refusal must come from grounded prompting (and later a reranker score).

## Query pipeline (implemented)

```
question → Retriever (embed_query, top_k=8) → top score < 0.55? → REFUSAL, LLM not called
                                             → prompt: system rules + numbered passages [1]..[8]
                                             → OllamaLLM (streams) → parse [n] → citations
```

- **Retriever**: `min_similarity` checks only the *best* match (off-topic floor). Once on-topic, all top_k chunks go to the LLM — supporting chunks of multi-doc answers score lower.
- **Prompt** (`prompts.py`): passages numbered `[n]` with header `Source | Section | About` (About = `section_context`, so the LLM knows whose record a chunk is). Model cites by number; `cited_indices` maps back to chunks and drops hallucinated numbers.
- **Refusal** is a fixed sentence (`prompts.REFUSAL`) so code can detect it (`is_refusal`).
- **Domain profile**: `RAG_DOMAIN` fills `{domain}` in the system prompt; `RAG_SYSTEM_PROMPT_FILE` replaces it entirely (`{domain}` / `{refusal}` placeholders). New document set = new collection + domain + docs, no code change.
- **`llm_num_ctx=8192` is set explicitly** — Ollama silently truncates prompts beyond its default context (2–4K), which would drop retrieved passages without any error.
- **Incremental ingest**: compares `doc_hash` per source with `store.indexed_sources()`; re-embeds only new/changed files, deletes removed ones. Embeds *before* deleting old chunks (embedding failure leaves old version intact). A file that fails to load keeps its old index entry. Chunk-setting changes are **not** detected — use `--rebuild`.
- **Answer grading** (`evaluation.py`): `correct` / `hedged` (has facts but also refuses) / `false_refusal` / `wrong` / `hallucinated`. Key facts match case-insensitively on word boundaries with `$`/thousands-commas normalized. No LLM judge yet.
- **Prompt findings (measured):** forbidding hedging ("I don't know… but the answer is X") and requiring complete details fixed hedging (1 → 0) and raised policy_rule 82% → 100%, multi_doc 75% → 100%. A prompt hint explaining flattened tables had **zero** effect (identical 2/8 on table questions with and without it, 3 runs) and was removed. Don't tune prompts against table questions — the text is scrambled upstream; fix extraction instead. **Domain role framing backfires on a 7B model:** "You are a health insurance member-services assistant" plus a list of insurance terms (deductibles, copays, exclusions…) made it answer from industry priors instead of the record — rec-07 blamed an "exclusion" when the record says step therapy, mul-01 used a generic $30 specialist copay (both repeatable, 3/3 runs). Dropping the term list did not help; dropping "health insurance" from the role (→ "customer support assistant") fixed rec-07. Keep the role domain-neutral and let `RAG_DOMAIN` name the documents.
- **LLM output is not fully reproducible** even at temperature 0.1 with identical prompts (table answers flipped between runs: med-09, den-03). Treat ±2 questions on the 51-item set as noise; confirm small effects with repeated subset runs (`--only`). Re-runs of identical prompts are much faster (Ollama prompt cache) — don't compare latency across repeated runs.
- Latency on this Mac: ~15s per answered question (8 passages of prefill on a 7B model); off-topic refusals ~0.2s.

## Data & known retrieval issues

`data/raw/` holds fictional "Bayview Shield Health Plans" documents: medical/dental/vision plan guides (PDF, table-heavy), member policy handbook, member records, provider directory, department directory (TXT). 7 files → 36 Documents → 228 chunks.

- ✅ Fixed: TXT banner sections (`=====` / `#####`) are now section boundaries. Retrieval probe went 5/7 → 7/7 hit@5.
- ✅ Fixed: member-record continuation chunks now carry `Member ID | Subscriber` context (member_record hit@1 38% → 75%).
- **Dense embeddings ignore opaque IDs** (`M100234`, claim/PA/NPI numbers). rec-01 and rec-08 still miss: the answer chunk literally contains `Member ID: M100234`, yet "…member M100234…" ranks it 16th while the same question by name ranks it 1st. Not a chunking problem — needs keyword/BM25 hybrid search (Phase 2).
- **PDF tables extract poorly** (column headers split across lines, wrapped cells) — e.g. med-05 (Tier 4 drug row) at rank 13. Candidate fix: `page.find_tables()` → Markdown tables.
- **Multi-doc questions need both passages in top-k** (hit@5 = 25%): the second document usually ranks 6–9. Options: larger top_k + reranker, or query decomposition.
- **`RAG_MIN_SIMILARITY=0.35` is a no-op** — see Evaluation: similarity can't separate answerable from unanswerable. Off-topic questions ("capital of France") score 0.49–0.56, so ~0.5 is a reasonable floor for clearly irrelevant input only.

## Architecture

```
INGEST:  docs → Loader → Chunker → Embedder → VectorStore (Chroma)
QUERY:   question → Embedder → VectorStore.query(top_k) → score filter → Prompt → LLM → answer + citations
```

### Key design decisions

- **Metadata on every chunk:** `source`, `page`, `chunk_id`, `doc_hash` (plus `heading_path` for Markdown). Citations depend on `source` + `page`; `doc_hash` makes ingestion idempotent (re-ingesting unchanged files is a no-op).
- **Chunk IDs are deterministic** (derived from `doc_hash` + chunk index) so upserts replace rather than duplicate.
- **Chunking:** recursive split on paragraphs → sentences → words. Defaults `chunk_size=800` chars, `chunk_overlap=150`. Markdown splits on headings first. Chunking is the biggest quality lever — keep it configurable, never hardcode.
- **Retrieval:** cosine similarity, `top_k=5`. `min_similarity` is only a floor for clearly off-topic input (skip the LLM and say "I don't know"); the eval showed it **cannot** catch on-topic-but-unanswerable questions. The primary anti-hallucination guard is the grounded prompt (answer only from context, else say so), to be backed by a reranker in Phase 2.
- **Prompting:** answer only from provided context; cite as `[source, p.N]`; say so when context is insufficient. Context chunks are numbered and labeled. Temperature 0.1.
- **Swappable components:** `Embedder`, `VectorStore`, `LLM` are small `typing.Protocol` interfaces. Phase 2 swaps (Qdrant, vLLM, rerankers) should be one new class, not a rewrite.
- **No framework:** the pipeline is intentionally hand-written (~300 lines) so each stage is visible and testable.

## Configuration

All settings live in `src/rag/config.py` and are overridable via `.env` / environment variables with the `RAG_` prefix:

| Variable | Default | Purpose |
|---|---|---|
| `RAG_OLLAMA_HOST` | `http://localhost:11434` | Ollama server |
| `RAG_LLM_MODEL` | `qwen2.5:7b-instruct` | Generation model |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `RAG_DOCS_DIR` | `data/raw` | Input documents |
| `RAG_CHROMA_DIR` | `data/chroma` | Vector DB path |
| `RAG_COLLECTION` | `docs` | Chroma collection (name must be 3–512 chars) |
| `RAG_CHUNK_SIZE` | `800` | Characters per chunk |
| `RAG_CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `RAG_TOP_K` | `5` | Chunks retrieved per question |
| `RAG_MIN_SIMILARITY` | `0.35` | Below this, refuse to answer |
| `RAG_TEMPERATURE` | `0.1` | LLM sampling temperature |

Changing `RAG_EMBED_MODEL` or chunking settings requires re-ingesting (wipe `data/chroma/`) — vectors from different models/settings must not be mixed.

## Conventions

- Type hints everywhere; dataclasses or pydantic models for `Document` / `Chunk` / `RetrievedChunk`.
- No hardcoded paths, model names, or tuning values — read from `Settings`.
- Unit tests must not require Ollama: use fake `Embedder`/`LLM` implementations. Tests that hit Ollama are marked `@pytest.mark.integration`.
- Any change to chunking, retrieval, or prompting should be judged by re-running `eval/run_eval.py` and comparing to the previous baseline — not by eyeballing one answer.
- Ruff, line length 100.

## Environment gotchas

- **Do not `brew install` CLI tools on this machine** — Homebrew lacks bottles for this macOS SDK and falls back to compiling LLVM from source (hours). Use prebuilt binaries / standalone installers.
- `uv` lives at `~/.local/bin/uv` and may not be on `PATH` in a fresh shell.
- Chroma 1.x rejects collection names shorter than 3 characters.
- The first LLM call after idle takes a few seconds (model load); subsequent calls are fast.
