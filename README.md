# RAG-DocsQA

Ask questions about your documents (PDF, TXT, Markdown) and get answers with citations to the
source file and page. **Runs entirely on your machine**: the LLM and embeddings are served by
[Ollama](https://ollama.com), so there are no API keys and no data leaves the laptop.

```text
$ uv run rag ask "What is the copay for a molar root canal on the Dental Copay DHMO?"

The copay for a root canal on a molar under the Dental Copay DHMO plan is $350. This can be
found in passage [1].

Sources
  [1] bayview_dental_plans_guide.pdf, p.4 — Dental Insurance Plans Guide > 7. Dental Copay DHMO Fee Schedule
```

The pipeline is hand-written instead of built on LangChain or LlamaIndex, so every stage stays
small, visible and testable. Every quality change is measured against a 51-question
evaluation set.

## How it works

```text
INGEST   documents ─► loader ─► chunker ─► embedder ─► ChromaDB
                     (pages,   (800 chars,  (nomic-embed-text)
                      tables,   headings,
                      headings) record context)

QUERY    question ─┬─► vector search (top 20) ─┐
                   │                           ├─► rank fusion ─► top 8 ─► off-topic? ─► refuse (LLM not called)
                   └─► BM25 keywords (top 20) ─┘                              │
                                                                              └─► numbered passages ─► qwen2.5:7b ─► answer + [n] citations
```

| Stage | What it does |
|---|---|
| **Loading** (`loaders.py`) | PDFs become one document per page. Detected tables become self-describing rows (`Plan: Gold \| Member pays: $6,000`), font-based headings become Markdown headings, and running headers/footers are removed. When a table continues onto a new page, its caption is repeated there. Encrypted, corrupt and scanned PDFs are rejected with a clear reason. |
| **Chunking** (`chunking.py`) | Recursive splitting (paragraph → line → sentence → word), with overlap only when a cut falls inside a paragraph. Every chunk gets a section path (`Guide > 6.3 Choice Gold PPO > Costs at a glance`). Continuation chunks of a record get its identity (`Member ID: M100234 \| Subscriber: …`), so the model knows whose record it is reading. |
| **Embedding** (`embeddings.py`) | Ollama `nomic-embed-text` with separate document and query prefixes. |
| **Storage** (`store.py`) | Persistent ChromaDB with cosine similarity. Chunk IDs are deterministic, and re-ingesting only re-embeds files that changed. |
| **Retrieval** (`retriever.py`, `keyword.py`) | Hybrid search: vector results and BM25 keyword results ([rank-bm25](https://github.com/dorianbrown/rank_bm25)) are merged by reciprocal rank fusion. Keywords catch exact identifiers like `M100234` that embeddings ignore. The keyword index is built in memory from the stored chunks, so ingest is unchanged. A question whose best vector match is below the off-topic floor is refused without calling the LLM. |
| **Generation** (`prompts.py`, `generator.py`) | Grounded prompt with numbered passages. The answer streams, and `[n]` citations map back to file and page. When the passages don't contain the answer, it gives a fixed refusal sentence. |

## Quick start

**Prerequisites:** [uv](https://docs.astral.sh/uv/) and [Ollama](https://ollama.com) (about 5 GB of
models; a 16 GB Apple Silicon Mac is plenty).

```bash
ollama pull qwen2.5:7b-instruct
ollama pull nomic-embed-text

git clone https://github.com/JigishaB123/RAG-DocsQA.git && cd RAG-DocsQA
uv sync
cp .env.example .env
```

Put your documents in `data/raw/` (subfolders are fine), then:

```bash
uv run rag ingest                          # index new/changed files
uv run rag ask "your question"             # streamed answer with citations
uv run rag ask "your question" --show-context   # also show retrieved passages and scores
uv run rag status                          # what's indexed + active config
uv run rag ingest --rebuild                # required after changing chunk settings or embed model
```

## Configuration

All settings come from environment variables or `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `RAG_LLM_MODEL` | `qwen2.5:7b-instruct` | Generation model (any Ollama model) |
| `RAG_EMBED_MODEL` | `nomic-embed-text` | Embedding model (changing it requires `--rebuild`) |
| `RAG_DOCS_DIR` / `RAG_CHROMA_DIR` | `data/raw` / `data/chroma` | Input documents / vector database |
| `RAG_COLLECTION` | `docs` | Chroma collection name |
| `RAG_CHUNK_SIZE` / `RAG_CHUNK_OVERLAP` | `800` / `150` | Chunk size and overlap, in characters |
| `RAG_TOP_K` | `8` | Passages given to the LLM |
| `RAG_MIN_SIMILARITY` | `0.55` | Below this best vector-match score the question is treated as off-topic |
| `RAG_HYBRID` | `true` | BM25 keyword search fused with vector search (`false` = vector only) |
| `RAG_HYBRID_CANDIDATES` / `RAG_RRF_K` | `20` / `60` | Results taken from each list before fusion / fusion damping constant |
| `RAG_KEYWORD_HEADINGS` | `true` | Include section paths in the keyword index |
| `RAG_TEMPERATURE` | `0.1` | LLM sampling temperature |
| `RAG_LLM_NUM_CTX` | `8192` | LLM context window. Set explicitly because Ollama's default silently truncates long prompts. |
| `RAG_DOMAIN` | `the provided documents` | Names your document set in the system prompt |
| `RAG_SYSTEM_PROMPT_FILE` | — | Replaces the system prompt entirely |

A new document set needs no code changes: point `RAG_DOCS_DIR` at it, choose a new
`RAG_COLLECTION`, and set `RAG_DOMAIN`.

## Evaluation

`eval/qa_set.jsonl` has 51 questions about a fictional health-insurer document set (3
table-heavy PDF plan guides plus 4 text files). Each question has a reference answer, key
facts and evidence quotes verified against the extracted text. The set covers fact lookups,
policy rules, member records, table lookups, questions spanning two documents, a calculation,
and 5 questions the documents can't answer.

```bash
uv run python eval/run_eval.py --save            # retrieval: hit@k, MRR (seconds)
uv run python eval/run_answer_eval.py --save     # end-to-end answers (~12 min)
uv run python eval/run_answer_eval.py --only med-02,rec-01   # a quick subset
```

Answers are graded automatically on whether the key facts are present (no LLM judge). Results
are saved in `eval/results/`.

**Current results** (qwen2.5:7b, top_k 8):

| Retrieval | hit@1 | hit@3 | hit@5 | hit@10 | MRR |
|---|---|---|---|---|---|
| Vector only | 65% | 76% | 83% | 89% | 0.736 |
| **Hybrid (BM25 + vector)** | **72%** | **89%** | **91%** | **96%** | **0.805** |

| Answers | Result |
|---|---|
| Correct overall | **45/51 (88%)** with hybrid search (42/51 vector only) |
| Unanswerable questions refused | 5/5, with zero hallucinated answers in every run so far |
| Table questions | 4/7 → 6/7 after table-aware PDF extraction |
| Latency | ~13–22 s median per question on an M-series Mac (keyword search itself adds ~0 ms); off-topic refusals ~0.2 s |

**Lessons from the eval:**
- **Prefixes matter.** nomic-embed-text's task prefixes raised hit@5 from 4/7 to 5/7 on an
  early 7-question probe.
- **Give records an identity.** Adding the record's "who" to continuation chunks raised
  member-record hit@1 from 38% to 75%.
- **Similarity can't detect unanswerable questions.** On-topic but unanswerable questions
  score just as high as answerable ones, so refusal comes from the grounded prompt, not from
  a threshold.
- **Keep the role neutral.** Telling a 7B model it is a "health insurance assistant" made it
  answer from industry norms instead of the documents.
- **Fix extraction, not prompts.** Prompt hints about scrambled tables had no effect; parsing
  the tables properly fixed them.
- **Embeddings miss exact identifiers.** "Member M100234" ranked that member's record 16th
  with vectors alone; adding BM25 keyword search fixed it and raised MRR from 0.736 to 0.805.

**Known failures** (the targets for the reranker):
- **Crowding:** many near-identical rows from one table can push the answer chunk out of the
  top 8 (med-02).
- **Picking the right chunk within one record:** an ID matches all of a member's chunks, but
  the answer line may not share the question's words (rec-08).
- **Answers sensitive to passage order:** with the right passage retrieved, the 7B model
  still sometimes omits a detail or refuses (prv-02, mul-01, mul-02). These failures
  repeat on every run.

## Project layout

```text
src/rag/
  models.py        Document / Chunk / RetrievedChunk types
  config.py        Settings (pydantic-settings, RAG_ env prefix)
  loaders.py       PDF / TXT / MD loading, table + heading extraction
  chunking.py      recursive splitter, section paths, record context
  embeddings.py    Embedder protocol + Ollama implementation
  store.py         VectorStore protocol + ChromaDB implementation
  keyword.py       BM25 keyword index (rank-bm25) + reciprocal rank fusion
  retriever.py     question → top-k chunks (hybrid), off-topic floor
  prompts.py       system prompt, numbered passages, citation parsing
  generator.py     LLM protocol + streaming Ollama implementation
  pipeline.py      incremental ingest() and ask()
  evaluation.py    deterministic answer grading
  cli.py           `rag` command (typer + rich)
eval/              QA set, retrieval + answer eval scripts, saved results
tests/             unit tests (no Ollama needed) + eval-set validation
```

Embedder, vector store and LLM are small `typing.Protocol` interfaces, so swapping in a
different backend means writing one new class.

## Development

```bash
uv run pytest                                  # unit tests; fakes stand in for Ollama
uv run ruff check . && uv run ruff format .    # lint + format
```

`tests/test_eval_set.py` checks that every evidence quote in the QA set exists on its page and
survives chunking, so the eval set is tested like code.

## Roadmap

- [x] **Phase 1, simple RAG:** loading, chunking, embedding, retrieval, grounded generation
  with citations, CLI, retrieval + answer evaluation
- [ ] **Phase 2, production grade:**
  - [x] hybrid search (BM25 + vectors)
  - [ ] cross-encoder reranking
  - [ ] OCR for scanned PDFs
  - [ ] FastAPI service with streaming
  - [ ] observability
  - [ ] Docker
  - [ ] evaluation in CI
