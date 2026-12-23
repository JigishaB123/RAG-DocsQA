# CLAUDE.md

Guidance for Claude Code when working in this repository.

## Project overview

**RAG-DocQA** — a Retrieval-Augmented Generation system that ingests documents (PDF, TXT, Markdown) and answers questions about them accurately, with citations to source and page.

The project is built in two phases:

| Phase | Goal | Status |
|---|---|---|
| **1 — Simple RAG** | Hand-rolled, readable pipeline: load → chunk → embed → store → retrieve → generate. CLI interface. Eval harness for a baseline. | ✅ Complete (ingest → retrieve → generate, CLI, retrieval + answer eval, table-aware PDF extraction). Remaining failures need Phase 2 |
| **2 — Production grade** | Hybrid search (BM25 + vector), cross-encoder reranking, OCR for scanned PDFs, FastAPI service, streaming, observability, Docker, eval in CI. | 🔄 In progress: ✅ hybrid search (default on). Next: reranker |

**Fully local by design.** All inference runs on-device through Ollama — no paid APIs, no API keys. Do not introduce hosted LLM/embedding providers or orchestration frameworks (LangChain, LlamaIndex) without asking the user first. Small focused libraries are fine when the user picks them (e.g. `rank-bm25`).

## Tech stack

| Layer | Choice | Notes |
|---|---|---|
| Language | Python 3.12 (uv-managed) | `requires-python = ">=3.11,<3.13"`. System Python is 3.15 — too new for chromadb/pymupdf wheels; never use it. |
| Package manager | `uv` | Installed at `~/.local/bin/uv` |
| LLM | Ollama `qwen2.5:7b-instruct` | ~4.7 GB, runs fine on the 16 GB M-series Mac |
| Embeddings | Ollama `nomic-embed-text` | 768-dim |
| Vector store | ChromaDB (persistent, local) | Stored in `data/chroma/`; cosine distance |
| Keyword search | `rank-bm25` (`BM25Okapi`) | In-memory index built from the stored chunks; no persistence needed |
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
├── README.md               # user-facing overview, quick start, current results
├── docs/
│   └── architecture.html   # interactive beginner explainer (published artifact, see below)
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
│   ├── keyword.py          # BM25 index (rank-bm25), tokenizer, rank fusion  ✅
│   ├── retriever.py        # question → top-k chunks (hybrid); off-topic floor ✅
│   ├── prompts.py          # system prompt, numbered context, citation parse ✅
│   ├── generator.py        # LLM protocol + OllamaLLM (streaming)          ✅
│   ├── pipeline.py         # incremental ingest() and ask()                ✅
│   ├── evaluation.py       # deterministic answer grading (key facts)      ✅
│   └── cli.py              # typer app: ingest, ask, status               ✅
├── eval/
│   ├── qa_set.jsonl        # 51 Q/A items with verified evidence quotes         ✅
│   ├── run_eval.py         # retrieval eval via Retriever (vector or hybrid): hit@k, MRR ✅
│   ├── run_answer_eval.py  # end-to-end answer eval (slow: ~15s/question)        ✅
│   └── results/            # saved runs (retrieval-<timestamp>.json) — commit baselines
└── tests/
```

Files marked ✅ exist; the rest are **planned, not yet written**.

### Loaders (implemented)

- `load_document(path, base_dir=None) -> list[Document]` — raises `LoaderError` on any failure.
- `load_directory(dir) -> LoadReport` (`documents`, `loaded_files`, `skipped: {source: reason}`) — recursive, sorted, skips hidden files; one bad file never aborts the batch.
- PDF → one `Document` per non-empty page (`page` is 1-indexed; blank pages skipped without renumbering). Rejects encrypted, corrupt, and zero-text (scanned) PDFs.
- **PDF tables** (`page.find_tables()`): text blocks inside a table are dropped and replaced by `table_to_text` rows — one line per row, **every cell named by its column** (`Plan: Choice Gold PPO | Member pays: $6,000`), rows separated by blank lines so the chunker never cuts or overlaps mid-row. First row = header (pymupdf's `header.external` is not used — it mistakes a caption above a ruled table for the header); `ColN` placeholder headers become bare values. Positional formats (Markdown pipes) were rejected: a 7B model miscounts columns on 5–6 column plan tables.
- **Table caption carry-over**: if a page starts with a table and the previous page ended with a short (≤ 300 chars) plain paragraph, that paragraph is repeated at the top of the page. Otherwise a table split across pages loses its meaning ("Example C: three day hospital stay…" on p.21, the rows on p.22 — med-09).
- **PDF headings**: short all-bold lines whose font is ≥ 1.2× the body size (most common size by character count) become Markdown headings; levels = distinct heading sizes, largest = `#`, computed per document. Headings in effect at the end of a page are passed to the next as `Document.open_headings`, so continuation pages keep their section path.
- **Running headers/footers**: blocks in the top/bottom 10% of the page whose digit-normalized text repeats on ≥ half the pages (min 3) are removed.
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
- PDFs: the loader emits font-detected headings as Markdown, so pages go through `markdown_sections(text, doc.open_headings)` — text before the page's first heading inherits the carried-over path.
- **Section identity (`section_lead`)**: for .txt/.md sections about a single entity, the opening `Key: value` lines (max 2, e.g. `Member ID: M100234 | Subscriber: Priya Natarajan`) are attached as `Chunk.section_context` to **continuation** chunks that don't already contain them. No lead when: an opening key repeats in the section (a list, e.g. provider directory), values are sentences (>80 chars or end with `.`, e.g. glossary), or the section doesn't open with key-value lines. Never applied to PDFs. On the Bayview docs: 8 member records + 14 departments get a lead; 22 chunks carry context.
- `Chunk.text` = raw content (shown to LLM/citations); `Chunk.text_for_embedding` = `heading_path + section_context + text` — **embed this one**, not `.text`. `RetrievedChunk.section_context` exposes it for the prompt (the LLM needs to know whose record a claims chunk belongs to).
- `chunk_id` = `{sha1(source)[:8]}-{doc_hash[:12]}-p{page}-c{index}`: deterministic and unique across files/pages. When a file changes, delete its old chunks by `source` before upserting — otherwise stale higher-index chunks linger.
- Sizes are in **characters**, not tokens (800 chars ≈ 200 tokens; far under nomic-embed-text's limit).

### Embeddings (implemented)

- `Embedder` protocol: `embed_documents(texts)` / `embed_query(text)` — kept separate because nomic-embed-text needs task prefixes (`search_document: ` / `search_query: `). Measured on the Bayview docs: prefixes raised hit@5 from 4/7 to 5/7. Never embed queries with `embed_documents`.
- `OllamaEmbedder` batches (default 32) and converts connection / missing-model failures into `EmbeddingError` with an actionable hint.
- Indexing all 266 chunks takes ~6s on this Mac.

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
- `evidence.quote` must be an exact substring of the **extracted** text (copy from loader output, not the PDF — tables are linearized as `Header: value | …` rows). `page` is 1-indexed for PDFs, `null` for TXT.
- `evidence[].alt` (optional): other places the **same fact** is stated, e.g. `[{"page": 8, "quote": "..."}]` (inherits `source`). Any one location counts as retrieved. Use it when a correct chunk is otherwise scored a miss (med-01: family premium is in both the p.2 premium table and the p.8 plan table). Don't use separate `evidence` items for this — those are **all** required.
- `key_facts` must appear in `answer`; used for automatic answer grading — match on word boundaries, numbers with `$`/`,` normalized. Avoid weak facts like "not"/"yes".
- `tests/test_eval_set.py` verifies every quote exists on its page **and** survives chunking with current settings. If you change chunking and this fails, a quote got split — fix the quote, not the test.
- Retrieval hit@k = **all** evidence items found (each via its quote or any `alt`) in top-k chunks from the cited sources.

### Results history (chunk 800/150, nomic-embed-text, no reranker)

`run_eval.py` goes through `Retriever` (top 20, no floor), so it measures whichever mode `RAG_HYBRID` selects. Compare modes with `RAG_HYBRID=false uv run python eval/run_eval.py`.

| Change | hit@1 | hit@3 | hit@5 | hit@10 | MRR | member_record hit@1 / @5 | table_lookup hit@1 / @5 |
|---|---|---|---|---|---|---|---|
| Baseline | 54% | 74% | 85% | 91% | 0.662 | 38% / 62% | |
| + section identity context | 61% | 78% | 87% | 93% | 0.712 | 75% / 75% | |
| + paragraph-aware overlap | 61% | **83%** | **87%** | **93%** | 0.724 | 75% / 75% | 43% / 86% |
| + PDF tables as named rows, PDF headings, footer removal | 63% | 74% | 80% | 87% | 0.714 | 75% / 75% | 29% / 71% |
| + table caption carry-over, med-01 `alt` evidence | 65% | 76% | 83% | 89% | 0.736 | 75% / 75% | 43% / 86% |
| + hybrid search (BM25 + vector, RRF) (current) | **72%** | **89%** | **91%** | **96%** | **0.805** | 75% / 88% | **71% / 86%** |
| ↳ variant: headings excluded from BM25 (rejected) | 65% | 85% | 91% | 96% | 0.764 | 75% / 88% | 57% / 86% |

Current by category hit@5: fact_lookup 100%, policy_rule 100%, calculation 100%, member_record 88%, table_lookup 86%, multi_doc 50%.

Hybrid fixed rec-01 (member ID, rank 17 → top 5), med-09 (12 → top 5), pol-06, mul-03. Still missing: med-02 (rank 17, crowding), rec-08 (not in top 20), mul-01 / mul-04 (second document ranks 7–9). Indexing heading paths in BM25 helps (0.805 vs 0.764), contrary to the worry that it would amplify table-row crowding.

PDF extraction made tables *readable* (answer eval table_lookup 57% → 86%) but cost hit@3/@5: each benefit-table row is now its own paragraph sharing the plan's heading path and the word "deductible", so ~6 near-identical rows of one plan's benefits table fill the top-k and push out the chunk with the answer (med-02 rank 15, med-09 rank 12, pol-06 rank 7). This is **crowding** — fix with a reranker, not more loader tuning (hybrid search recovered med-09 but not med-02).

### Answer quality history (`run_answer_eval.py`, qwen2.5:7b, top_k 8)

| Change | Correct | Answerable | Unanswerable refused | Hedged | False refusal | Wrong | table_lookup |
|---|---|---|---|---|---|---|---|
| Baseline prompt v1 (re-graded) | 39/51 (76%) | 34/46 | 5/5 | 1 | 6 | 5 | 57% |
| Prompt v2: no hedging + completeness (+ table hint) | 40/51 (78%) | 35/46 | 5/5 | 0 | 4 | 7 | 29% |
| Prompt v3 (table hint removed) + paragraph-aware overlap | 42/51 (82%) | 37/46 | 5/5 | 0 | 4 | 5 | 57% |
| Prompt v4a: "health insurance member-services assistant" role (rejected) | 40/51 (78%) | 35/46 | 5/5 | 0 | 4 | 7 | 57% |
| Prompt v4: "customer support assistant" role + "own plan, not industry practice" | 41/51 (80%) | 36/46 | 5/5 | 0 | 4 | 6 | 57% |
| v4 + PDF tables as named rows, headings, footer removal | 42/51 (82%) | 37/46 | 5/5 | 0 | 3 | 6 | 86% |
| + hybrid search (current) | **45/51 (88%)** | **40/46** | 5/5 | 0 | 3 | **3** | 86% |

PDF extraction fixed med-05, den-02, vis-03 (tables now readable) and mul-01 (now finds Priya's $70 Value Silver copay; was wrong 3/3 under v4). A subset re-run after the caption carry-over also fixed med-03 (acupuncture) → ~43/51, not confirmed by a full run.

Hybrid search fixed rec-01, med-09 (calculation now 100%), prv-04, med-03, vis-02, rec-04.

Remaining failures (current, hybrid):
- **Generation, not retrieval** — retrieval rank unchanged or better under hybrid, yet wrong on 3/3 runs (repeatable, not noise): prv-02 (evidence at [1], omits "Cantonese"), mul-02 (both evidence passages in top 3 plus the p.20 "Bronze excludes chiropractic" row, still refuses — possibly confuses Kevin *Liu* with Dr. Kevin *Tran*), mul-01 (back to the generic $30 copay; has flipped between runs before). The 7B model is sensitive to passage set/order; a reranker giving fewer, better-ordered passages may help.
- **Crowding**: med-02 (false refusal, evidence rank 17).
- **Within-record selection**: rec-08 — `M100234` matches all 6 of Priya's chunks (the ID is in `section_context`), and the answer line ("Out of pocket: $2,980 met of $8,000") shares none of "paid / toward / maximum" and sits in a long chunk (BM25 length penalty). Reranker job.
- **pol-07** drops the "$25" fee (wrong since the PDF extraction change).
- **Flaky** under every prompt, count as noise: dep-03, dep-05.
- Zero hallucinated answers to unanswerable questions in every run.
- Answer-eval latency: median 22s in the hybrid run vs 13s before, but BM25 adds ~0 ms (retrieval eval: 32 ms/query either way) — the earlier run likely benefited from Ollama's prompt cache. Don't compare latency across runs.

**Similarity threshold cannot detect unanswerable questions:** unanswerable top-1 scores (median 0.745, max 0.762) overlap answerable ones (min 0.608, median 0.758) — on-topic-but-unanswerable questions look relevant. Do not rely on `RAG_MIN_SIMILARITY` for refusal; use it only as a low floor for clearly off-topic input. Refusal must come from grounded prompting (and later a reranker score).

## Query pipeline (implemented)

```
question → Retriever ─┬─ vector: embed_query → Chroma top 20 ─┐
                      └─ BM25: tokenize → KeywordIndex top 20 ─┴─ RRF → top 8
          → best *vector* score < 0.55? → REFUSAL, LLM not called
          → prompt: system rules + numbered passages [1]..[8]
          → OllamaLLM (streams) → parse [n] → citations
```

- **Retriever**: `min_similarity` checks only the *best vector* match (off-topic floor; BM25 scores have no fixed scale, so they never decide off-topic). Once on-topic, all top_k chunks go to the LLM — supporting chunks of multi-doc answers score lower.
- **Hybrid search** (`keyword.py`, `RAG_HYBRID=true` by default): `KeywordIndex` wraps `rank_bm25.BM25Okapi` over `heading_path + section_context + text` (same text as the embedding). Built lazily from `store.all_chunks()` on first query; `RAGPipeline.ingest()` calls `retriever.invalidate()`. Fusion: reciprocal rank fusion, `score = Σ 1/(rrf_k + rank)` with `rrf_k=60`, over the top `hybrid_candidates=20` of each list — ranks only, so cosine and BM25 scales never need calibrating. In hybrid mode `RetrievedChunk.score` is the fused RRF score (~0.01–0.03), not cosine; `RetrievalResult.top_score` stays the vector similarity.
- **Tokenizer** (`tokenize`): lowercase, strip thousands-commas (`$1,236` → `1236`), split on non-alphanumerics (`M100234` → `m100234`), drop question-filler stopwords only — domain words stay (BM25 IDF already down-weights them). `BM25Okapi` quirk: terms in > half the chunks get a floored (epsilon) IDF.
- **Prompt** (`prompts.py`): passages numbered `[n]` with header `Source | Section | About` (About = `section_context`, so the LLM knows whose record a chunk is). Model cites by number; `cited_indices` maps back to chunks and drops hallucinated numbers.
- **Refusal** is a fixed sentence (`prompts.REFUSAL`) so code can detect it (`is_refusal`).
- **Domain profile**: `RAG_DOMAIN` fills `{domain}` in the system prompt; `RAG_SYSTEM_PROMPT_FILE` replaces it entirely (`{domain}` / `{refusal}` placeholders). New document set = new collection + domain + docs, no code change.
- **`llm_num_ctx=8192` is set explicitly** — Ollama silently truncates prompts beyond its default context (2–4K), which would drop retrieved passages without any error.
- **Incremental ingest**: compares `doc_hash` per source with `store.indexed_sources()`; re-embeds only new/changed files, deletes removed ones. Embeds *before* deleting old chunks (embedding failure leaves old version intact). A file that fails to load keeps its old index entry. Chunk-setting changes are **not** detected — use `--rebuild`.
- **Answer grading** (`evaluation.py`): `correct` / `hedged` (has facts but also refuses) / `false_refusal` / `wrong` / `hallucinated`. Key facts match case-insensitively on word boundaries with `$`/thousands-commas normalized. No LLM judge yet.
- **Prompt findings (measured):** forbidding hedging ("I don't know… but the answer is X") and requiring complete details fixed hedging (1 → 0) and raised policy_rule 82% → 100%, multi_doc 75% → 100%. A prompt hint explaining flattened tables had **zero** effect (identical 2/8 on table questions with and without it, 3 runs) and was removed. Don't tune prompts against table questions — the text is scrambled upstream; fix extraction instead. **Domain role framing backfires on a 7B model:** "You are a health insurance member-services assistant" plus a list of insurance terms (deductibles, copays, exclusions…) made it answer from industry priors instead of the record — rec-07 blamed an "exclusion" when the record says step therapy, mul-01 used a generic $30 specialist copay (both repeatable, 3/3 runs). Dropping the term list did not help; dropping "health insurance" from the role (→ "customer support assistant") fixed rec-07. Keep the role domain-neutral and let `RAG_DOMAIN` name the documents.
- **LLM output is not fully reproducible** even at temperature 0.1 with identical prompts (table answers flipped between runs: med-09, den-03). Treat ±2 questions on the 51-item set as noise; confirm small effects with repeated subset runs (`--only`). Re-runs of identical prompts are much faster (Ollama prompt cache) — don't compare latency across repeated runs.
- Latency on this Mac: ~13–15s per answered question (8 passages of prefill on a 7B model); off-topic refusals ~0.2s.

## Data & known retrieval issues

`data/raw/` holds fictional "Bayview Shield Health Plans" documents: medical/dental/vision plan guides (PDF, table-heavy), member policy handbook, member records, provider directory, department directory (TXT). 7 files → 36 Documents → 266 chunks.

- ✅ Fixed: TXT banner sections (`=====` / `#####`) are now section boundaries. Retrieval probe went 5/7 → 7/7 hit@5.
- ✅ Fixed: member-record continuation chunks now carry `Member ID | Subscriber` context (member_record hit@1 38% → 75%).
- ✅ Fixed (hybrid search): **dense embeddings ignore opaque IDs** (`M100234`, claim/PA/NPI numbers) — "…member M100234…" ranked the record 16th with vectors alone. BM25 fixed rec-01; rec-08 still misses (see answer failures: within-record selection).
- ✅ Fixed: PDF tables are extracted with `find_tables()` as self-describing rows (med-05 Tier 4 drug row rank 16 → 4; table answers 57% → 86%).
- **Table-row crowding**: many near-identical rows from one plan's benefits table fill the top-k (med-02). Hybrid search fixed med-09; med-02 needs a reranker.
- **Multi-doc questions need both passages in top-k** (hit@5 = 50% with hybrid, was 25%): the second document still ranks 7–9 for mul-01 / mul-04. Options: reranker, or query decomposition.
- **`RAG_MIN_SIMILARITY` (0.55) is only an off-topic floor** — see Evaluation: similarity can't separate answerable from unanswerable. Off-topic questions ("capital of France") score 0.49–0.56, so ~0.5 is a reasonable floor for clearly irrelevant input only.

## Architecture

```
INGEST:  docs → Loader → Chunker → Embedder → VectorStore (Chroma)
QUERY:   question → (Embedder → VectorStore.query) + KeywordIndex (BM25) → RRF → off-topic floor → Prompt → LLM → answer + citations
```

### Key design decisions

- **Metadata on every chunk:** `source`, `page`, `chunk_id`, `doc_hash` (plus `heading_path` for Markdown, sectioned TXT and PDFs with detected headings). Citations depend on `source` + `page`; `doc_hash` makes ingestion idempotent (re-ingesting unchanged files is a no-op).
- **Chunk IDs are deterministic** (derived from `doc_hash` + chunk index) so upserts replace rather than duplicate.
- **Chunking:** recursive split on paragraphs → sentences → words. Defaults `chunk_size=800` chars, `chunk_overlap=150`. Markdown splits on headings first. Chunking is the biggest quality lever — keep it configurable, never hardcode.
- **Retrieval:** hybrid — cosine similarity + BM25 fused by rank, `top_k=8` (vs 5: hit 87% → 91%, multi-doc 1/4 → 3/4). `min_similarity` is only a floor for clearly off-topic input (skip the LLM and say "I don't know"); the eval showed it **cannot** catch on-topic-but-unanswerable questions. The primary anti-hallucination guard is the grounded prompt (answer only from context, else say so), to be backed by a reranker in Phase 2.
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
| `RAG_TOP_K` | `8` | Chunks retrieved per question (all go to the LLM) |
| `RAG_MIN_SIMILARITY` | `0.55` | Best *vector* match below this = off-topic → refuse without calling the LLM |
| `RAG_HYBRID` | `true` | BM25 keyword search fused with vector search; `false` = vector only |
| `RAG_HYBRID_CANDIDATES` | `20` | Results taken from each list before fusion |
| `RAG_RRF_K` | `60` | Reciprocal rank fusion damping constant |
| `RAG_KEYWORD_HEADINGS` | `true` | Index `heading_path` in BM25 (MRR 0.805 vs 0.764 without) |
| `RAG_TEMPERATURE` | `0.1` | LLM sampling temperature |
| `RAG_LLM_NUM_CTX` | `8192` | Ollama context window (its default silently truncates prompts) |
| `RAG_MAX_ANSWER_TOKENS` | `512` | Generation length cap |
| `RAG_EMBED_BATCH_SIZE` | `32` | Texts per embedding request |
| `RAG_REQUEST_TIMEOUT_S` | `120` | Ollama request timeout |
| `RAG_DOMAIN` | `the provided documents` | Fills `{domain}` in the system prompt |
| `RAG_SYSTEM_PROMPT_FILE` | — | Full system prompt override |

Changing `RAG_EMBED_MODEL` or chunking settings requires re-ingesting (wipe `data/chroma/`) — vectors from different models/settings must not be mixed.

## Conventions

- Type hints everywhere; dataclasses or pydantic models for `Document` / `Chunk` / `RetrievedChunk`.
- No hardcoded paths, model names, or tuning values — read from `Settings`.
- Unit tests must not require Ollama: use fake `Embedder`/`LLM` implementations. Tests that hit Ollama are marked `@pytest.mark.integration`.
- Any change to chunking, retrieval, or prompting should be judged by re-running `eval/run_eval.py` and comparing to the previous baseline — not by eyeballing one answer.
- Env-var A/B runs in zsh: write `RAG_A=x RAG_B=y uv run ...` directly — `env $VAR` with a multi-assignment string doesn't word-split in zsh.
- Ruff, line length 100.

## Environment gotchas

- **Do not `brew install` CLI tools on this machine** — Homebrew lacks bottles for this macOS SDK and falls back to compiling LLVM from source (hours). Use prebuilt binaries / standalone installers.
- `uv` lives at `~/.local/bin/uv` and may not be on `PATH` in a fresh shell.
- Chroma 1.x rejects collection names shorter than 3 characters.
- The first LLM call after idle takes a few seconds (model load); subsequent calls are fast.
