"""Question -> relevant chunks, with an off-topic floor and optional hybrid search."""

from __future__ import annotations

from dataclasses import dataclass

from rag.embeddings import Embedder
from rag.keyword import KeywordIndex, reciprocal_rank_fusion
from rag.store import RetrievedChunk, VectorStore


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]  # passed to the LLM; empty when off-topic
    candidates: list[RetrievedChunk]  # everything retrieved, for debugging / --show-context
    top_score: float | None  # best *vector* similarity (the off-topic floor's input)

    @property
    def off_topic(self) -> bool:
        return not self.chunks


class Retriever:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        top_k: int,
        min_similarity: float,
        *,
        hybrid: bool = False,
        hybrid_candidates: int = 20,
        rrf_k: int = 60,
        keyword_headings: bool = True,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity
        self.hybrid = hybrid
        self.hybrid_candidates = hybrid_candidates
        self.rrf_k = rrf_k
        self.keyword_headings = keyword_headings
        self._keyword_index: KeywordIndex | None = None

    def invalidate(self) -> None:
        """Drop the keyword index; call after the store changes (it is rebuilt lazily)."""
        self._keyword_index = None

    def _keyword(self) -> KeywordIndex:
        if self._keyword_index is None:
            self._keyword_index = KeywordIndex(self.store.all_chunks(), self.keyword_headings)
        return self._keyword_index

    def retrieve(self, question: str) -> RetrievalResult:
        depth = max(self.top_k, self.hybrid_candidates) if self.hybrid else self.top_k
        vector = self.store.query(self.embedder.embed_query(question), top_k=depth)
        top = vector[0].score if vector else None
        if self.hybrid:
            keyword = self._keyword().search(question, depth)
            candidates = reciprocal_rank_fusion([vector, keyword], self.rrf_k)[: self.top_k]
        else:
            candidates = vector
        # Floor applies to the best *vector* match only: BM25 scores have no fixed scale.
        # Once the question is on-topic, keep all top_k: supporting chunks (e.g. the second
        # doc of a multi-doc answer) often score lower, and the LLM decides what to use.
        if top is None or top < self.min_similarity:
            return RetrievalResult(chunks=[], candidates=candidates, top_score=top)
        return RetrievalResult(chunks=candidates, candidates=candidates, top_score=top)
