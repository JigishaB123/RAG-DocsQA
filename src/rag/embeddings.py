"""Text embedding behind a small interface, with an Ollama implementation.

Documents and queries are embedded through *separate* methods because some models
(nomic-embed-text, e5, bge) are trained with different prefixes for each side, and
skipping them measurably hurts retrieval.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Protocol, runtime_checkable

import httpx
import ollama

logger = logging.getLogger(__name__)

Vector = list[float]

# Task prefixes required by specific embedding model families (matched by name substring).
_MODEL_PREFIXES: dict[str, tuple[str, str]] = {
    "nomic-embed-text": ("search_document: ", "search_query: "),
    "mxbai-embed-large": ("", "Represent this sentence for searching relevant passages: "),
}


class EmbeddingError(RuntimeError):
    """Embedding backend unavailable or returned something unusable."""


@runtime_checkable
class Embedder(Protocol):
    model_name: str

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]: ...

    def embed_query(self, text: str) -> Vector: ...


class OllamaEmbedder:
    def __init__(
        self,
        model: str = "nomic-embed-text",
        host: str = "http://localhost:11434",
        batch_size: int = 32,
        timeout_s: float = 120.0,
        client: ollama.Client | None = None,
    ) -> None:
        self.model_name = model
        self.batch_size = batch_size
        self._client = client or ollama.Client(host=host, timeout=timeout_s)
        self._doc_prefix, self._query_prefix = next(
            (p for key, p in _MODEL_PREFIXES.items() if key in model), ("", "")
        )

    def embed_documents(self, texts: Sequence[str]) -> list[Vector]:
        vectors: list[Vector] = []
        for i in range(0, len(texts), self.batch_size):
            batch = [self._doc_prefix + t for t in texts[i : i + self.batch_size]]
            vectors.extend(self._embed(batch))
            logger.debug("embedded %d/%d", min(i + self.batch_size, len(texts)), len(texts))
        return vectors

    def embed_query(self, text: str) -> Vector:
        return self._embed([self._query_prefix + text])[0]

    def _embed(self, inputs: list[str]) -> list[Vector]:
        if not inputs:
            return []
        try:
            response = self._client.embed(model=self.model_name, input=inputs)
        except (httpx.ConnectError, ConnectionError) as exc:
            raise EmbeddingError(
                "cannot reach Ollama — is it running? (open the Ollama app or run `ollama serve`)"
            ) from exc
        except ollama.ResponseError as exc:
            hint = f" — try `ollama pull {self.model_name}`" if exc.status_code == 404 else ""
            raise EmbeddingError(f"Ollama embed failed: {exc.error}{hint}") from exc

        vectors = [list(v) for v in response.embeddings]
        if len(vectors) != len(inputs):
            raise EmbeddingError(f"expected {len(inputs)} embeddings, got {len(vectors)}")
        return vectors
