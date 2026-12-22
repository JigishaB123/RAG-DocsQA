"""BM25 keyword search over the indexed chunks, and rank fusion with vector search.

Dense embeddings ignore opaque identifiers ("member M100234" ranks the record holding
``Member ID: M100234`` 16th). BM25 matches them exactly, and rare tokens carry the most
weight. The index is built in memory from the chunks already in the vector store, so
ingest is unchanged; for a few thousand chunks this takes milliseconds.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import replace

from rank_bm25 import BM25Okapi

from rag.store import RetrievedChunk

_NUMBER_COMMA = re.compile(r"(?<=\d),(?=\d{3}\b)")  # "1,236" -> "1236"
_TOKEN = re.compile(r"[a-z0-9]+")

# Question filler only. Domain words ("plan", "copay") stay: BM25's IDF already
# down-weights terms that appear everywhere.
# fmt: off
STOPWORDS = frozenset({
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
    "have", "how", "i", "if", "in", "is", "it", "its", "me", "my", "of", "on", "or", "so",
    "that", "the", "their", "there", "this", "to", "was", "what", "when", "where", "which",
    "who", "whom", "why", "will", "with", "would", "you", "your",
})
# fmt: on


def tokenize(text: str) -> list[str]:
    """Lowercased alphanumeric tokens: ``M100234`` -> ``m100234``, ``$1,236`` -> ``1236``."""
    text = _NUMBER_COMMA.sub("", text.lower())
    return [t for t in _TOKEN.findall(text) if t not in STOPWORDS]


def keyword_text(chunk: RetrievedChunk, include_heading: bool = True) -> str:
    """What gets indexed: the same heading + record identity + text that gets embedded."""
    parts = [chunk.heading_path if include_heading else "", chunk.section_context, chunk.text]
    return "\n".join(p for p in parts if p)


class KeywordIndex:
    def __init__(self, chunks: Sequence[RetrievedChunk], include_heading: bool = True) -> None:
        self.chunks = list(chunks)
        corpus = [tokenize(keyword_text(c, include_heading)) for c in self.chunks]
        # BM25Okapi divides by the average document length: an empty corpus would crash.
        self._bm25 = BM25Okapi(corpus) if self.chunks else None

    def search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        """Top chunks by BM25 score (``score`` = BM25 score; chunks with 0 are omitted)."""
        tokens = tokenize(query)
        if self._bm25 is None or not tokens:
            return []
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)[:top_k]
        return [replace(self.chunks[i], score=float(scores[i])) for i in ranked if scores[i] > 0]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievedChunk]], k: int = 60
) -> list[RetrievedChunk]:
    """Merge ranked lists by ``sum(1 / (k + rank))`` over the lists a chunk appears in.

    Uses ranks only, so cosine similarities and BM25 scores (different scales) never need
    calibrating against each other. ``score`` of each returned chunk is its fused score.
    """
    fused: dict[str, float] = {}
    first_seen: dict[str, RetrievedChunk] = {}
    for ranking in rankings:
        for rank, chunk in enumerate(ranking, start=1):
            fused[chunk.chunk_id] = fused.get(chunk.chunk_id, 0.0) + 1.0 / (k + rank)
            first_seen.setdefault(chunk.chunk_id, chunk)
    order = sorted(fused, key=lambda cid: fused[cid], reverse=True)
    return [replace(first_seen[cid], score=fused[cid]) for cid in order]
