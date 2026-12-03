"""Question -> relevant chunks, with an off-topic floor."""

from __future__ import annotations

from dataclasses import dataclass

from rag.embeddings import Embedder
from rag.store import RetrievedChunk, VectorStore


@dataclass(frozen=True, slots=True)
class RetrievalResult:
    chunks: list[RetrievedChunk]  # passed to the LLM; empty when off-topic
    candidates: list[RetrievedChunk]  # everything retrieved, for debugging / --show-context
    top_score: float | None

    @property
    def off_topic(self) -> bool:
        return not self.chunks


class Retriever:
    def __init__(
        self, embedder: Embedder, store: VectorStore, top_k: int, min_similarity: float
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.top_k = top_k
        self.min_similarity = min_similarity

    def retrieve(self, question: str) -> RetrievalResult:
        candidates = self.store.query(self.embedder.embed_query(question), top_k=self.top_k)
        top = candidates[0].score if candidates else None
        # Floor applies to the *best* match only. Once the question is on-topic, keep all
        # top_k: supporting chunks (e.g. the second doc of a multi-doc answer) often score
        # lower than the floor's intent suggests, and the LLM decides what to use.
        if top is None or top < self.min_similarity:
            return RetrievalResult(chunks=[], candidates=candidates, top_score=top)
        return RetrievalResult(chunks=candidates, candidates=candidates, top_score=top)
