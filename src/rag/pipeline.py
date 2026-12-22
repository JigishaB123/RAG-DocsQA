"""End-to-end orchestration: incremental ingest and question answering."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from rag.chunking import chunk_documents
from rag.config import Settings
from rag.embeddings import Embedder, OllamaEmbedder
from rag.generator import LLM, OllamaLLM
from rag.loaders import load_directory
from rag.models import Document
from rag.prompts import REFUSAL, build_user_message, cited_indices, is_refusal, load_system_prompt
from rag.retriever import RetrievalResult, Retriever
from rag.store import ChromaStore, RetrievedChunk, VectorStore

logger = logging.getLogger(__name__)


@dataclass
class IngestReport:
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)  # source -> reason
    chunks_written: int = 0
    total_chunks: int = 0


@dataclass
class Answer:
    question: str
    text: str
    refused: bool  # model (or off-topic floor) declined to answer
    off_topic: bool  # no passage cleared min_similarity; the LLM was not called
    citations: list[RetrievedChunk]  # passages the answer actually cites, in citation order
    cited_numbers: list[int]  # their [n] numbers in the prompt
    retrieval: RetrievalResult
    latency_s: float


class RAGPipeline:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        llm: LLM,
        settings: Settings,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.llm = llm
        self.settings = settings
        self.retriever = Retriever(
            embedder,
            store,
            settings.top_k,
            settings.min_similarity,
            hybrid=settings.hybrid,
            hybrid_candidates=settings.hybrid_candidates,
            rrf_k=settings.rrf_k,
            keyword_headings=settings.keyword_headings,
        )
        self.system_prompt = load_system_prompt(settings.domain, settings.system_prompt_file)

    @classmethod
    def from_settings(cls, settings: Settings) -> RAGPipeline:
        s = settings
        return cls(
            embedder=OllamaEmbedder(
                s.embed_model, s.ollama_host, s.embed_batch_size, s.request_timeout_s
            ),
            store=ChromaStore(s.chroma_dir, s.collection, s.embed_model),
            llm=OllamaLLM(
                s.llm_model,
                s.ollama_host,
                s.temperature,
                s.llm_num_ctx,
                s.max_answer_tokens,
                s.request_timeout_s,
            ),
            settings=s,
        )

    # ------------------------------------------------------------------ ingest

    def ingest(self, docs_dir: str | Path | None = None, rebuild: bool = False) -> IngestReport:
        """Bring the index in line with docs_dir, re-embedding only new or changed files.

        A file that fails to load keeps its previous index entry (a transient read error
        should not wipe it). Changing chunk settings requires rebuild=True.
        """
        docs_dir = Path(docs_dir or self.settings.docs_dir)
        loaded = load_directory(docs_dir)
        report = IngestReport(failed={**loaded.skipped})

        if rebuild:
            self.store.reset()
        indexed = self.store.indexed_sources()

        by_source: dict[str, list[Document]] = defaultdict(list)
        for doc in loaded.documents:
            by_source[doc.source].append(doc)

        for source, docs in by_source.items():
            previous = indexed.get(source)
            if previous == docs[0].doc_hash:
                report.unchanged.append(source)
                continue
            chunks = chunk_documents(docs, self.settings.chunk_size, self.settings.chunk_overlap)
            # Embed before deleting so an embedding failure leaves the old version intact.
            vectors = self.embedder.embed_documents([c.text_for_embedding for c in chunks])
            self.store.delete_source(source)
            self.store.upsert(chunks, vectors)
            report.chunks_written += len(chunks)
            (report.updated if previous else report.added).append(source)

        for source in sorted(set(indexed) - set(by_source) - set(loaded.skipped)):
            self.store.delete_source(source)
            report.removed.append(source)

        report.total_chunks = self.store.count()
        self.retriever.invalidate()
        return report

    # ------------------------------------------------------------------ ask

    def ask(self, question: str, on_token: Callable[[str], None] | None = None) -> Answer:
        start = time.perf_counter()
        retrieval = self.retriever.retrieve(question)

        if retrieval.off_topic:
            if on_token:
                on_token(REFUSAL)
            return Answer(
                question=question,
                text=REFUSAL,
                refused=True,
                off_topic=True,
                citations=[],
                cited_numbers=[],
                retrieval=retrieval,
                latency_s=time.perf_counter() - start,
            )

        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": build_user_message(question, retrieval.chunks)},
        ]
        text = self.llm.generate(messages, on_token=on_token).strip()
        numbers = cited_indices(text, len(retrieval.chunks))
        return Answer(
            question=question,
            text=text,
            refused=is_refusal(text),
            off_topic=False,
            citations=[retrieval.chunks[i - 1] for i in numbers],
            cited_numbers=numbers,
            retrieval=retrieval,
            latency_s=time.perf_counter() - start,
        )
