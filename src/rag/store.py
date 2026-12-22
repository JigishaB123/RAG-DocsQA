"""Vector store behind a small interface, with a persistent ChromaDB implementation.

The collection records which embedding model built it. Opening it with a different
model raises instead of silently mixing incompatible vectors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import chromadb

from rag.embeddings import Vector
from rag.models import Chunk


class StoreError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class RetrievedChunk:
    chunk_id: str
    text: str
    score: float  # cosine similarity in [-1, 1]; higher is more relevant
    metadata: dict[str, Any]

    @property
    def source(self) -> str:
        return self.metadata["source"]

    @property
    def page(self) -> int | None:
        return self.metadata.get("page")

    @property
    def heading_path(self) -> str:
        return self.metadata.get("heading_path", "")

    @property
    def section_context(self) -> str:
        """Identity of the section a continuation chunk belongs to (e.g. which member)."""
        return self.metadata.get("section_context", "")

    @property
    def citation(self) -> str:
        return f"{self.source}, p.{self.page}" if self.page else self.source


class VectorStore(Protocol):
    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Vector]) -> None: ...

    def delete_source(self, source: str) -> None: ...

    def query(
        self, embedding: Vector, top_k: int, where: dict[str, Any] | None = None
    ) -> list[RetrievedChunk]: ...

    def indexed_sources(self) -> dict[str, str]: ...

    def all_chunks(self) -> list[RetrievedChunk]: ...

    def count(self) -> int: ...

    def reset(self) -> None: ...


class ChromaStore:
    def __init__(self, path: str | Path, collection: str, embed_model: str) -> None:
        self.embed_model = embed_model
        self._name = collection
        self._client = chromadb.PersistentClient(path=str(path))
        self._collection = self._open()

    def _open(self) -> chromadb.Collection:
        col = self._client.get_or_create_collection(
            self._name,
            configuration={"hnsw": {"space": "cosine"}},
            metadata={"embed_model": self.embed_model},
            embedding_function=None,  # we always supply vectors; never download Chroma's default
        )
        built_with = (col.metadata or {}).get("embed_model")
        if built_with != self.embed_model:
            raise StoreError(
                f"collection '{self._name}' was built with embedding model '{built_with}', "
                f"but '{self.embed_model}' is configured. Re-index with a rebuild."
            )
        return col

    # ------------------------------------------------------------------ writes

    def upsert(self, chunks: Sequence[Chunk], embeddings: Sequence[Vector]) -> None:
        if len(chunks) != len(embeddings):
            raise StoreError(f"{len(chunks)} chunks but {len(embeddings)} embeddings")
        if not chunks:
            return
        ids = [c.chunk_id for c in chunks]
        if len(set(ids)) != len(ids):
            raise StoreError("duplicate chunk ids in a single upsert")

        step = self._client.get_max_batch_size()
        for i in range(0, len(chunks), step):
            batch = chunks[i : i + step]
            self._collection.upsert(
                ids=[c.chunk_id for c in batch],
                embeddings=[list(e) for e in embeddings[i : i + step]],
                documents=[c.text for c in batch],
                metadatas=[c.metadata() for c in batch],
            )

    def delete_source(self, source: str) -> None:
        self._collection.delete(where={"source": source})

    def reset(self) -> None:
        """Drop and recreate the collection (e.g. after changing embedding model)."""
        self._client.delete_collection(self._name)
        self._collection = self._open()

    # ------------------------------------------------------------------ reads

    def query(
        self, embedding: Vector, top_k: int, where: dict[str, Any] | None = None
    ) -> list[RetrievedChunk]:
        if self.count() == 0:
            return []
        res = self._collection.query(
            query_embeddings=[list(embedding)],
            n_results=top_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        return [
            RetrievedChunk(chunk_id=cid, text=doc, score=1.0 - dist, metadata=dict(meta))
            for cid, doc, meta, dist in zip(
                res["ids"][0],
                res["documents"][0],
                res["metadatas"][0],
                res["distances"][0],
                strict=True,
            )
        ]

    def indexed_sources(self) -> dict[str, str]:
        """{source: doc_hash} for everything in the index — drives incremental ingest."""
        res = self._collection.get(include=["metadatas"])
        return {m["source"]: m["doc_hash"] for m in res["metadatas"] or []}

    def all_chunks(self) -> list[RetrievedChunk]:
        """Every stored chunk (``score`` 0.0), e.g. to build a keyword index."""
        res = self._collection.get(include=["documents", "metadatas"])
        return [
            RetrievedChunk(chunk_id=cid, text=doc, score=0.0, metadata=dict(meta))
            for cid, doc, meta in zip(
                res["ids"], res["documents"] or [], res["metadatas"] or [], strict=True
            )
        ]

    def count(self) -> int:
        return self._collection.count()
