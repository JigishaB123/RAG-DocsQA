"""LLM behind a small interface, with an Ollama implementation."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import Protocol, runtime_checkable

import httpx
import ollama

Message = dict[str, str]  # {"role": "system" | "user" | "assistant", "content": ...}


class GenerationError(RuntimeError):
    """LLM backend unavailable or returned something unusable."""


@runtime_checkable
class LLM(Protocol):
    model_name: str

    def generate(
        self, messages: list[Message], on_token: Callable[[str], None] | None = None
    ) -> str: ...


class OllamaLLM:
    def __init__(
        self,
        model: str = "qwen2.5:7b-instruct",
        host: str = "http://localhost:11434",
        temperature: float = 0.1,
        num_ctx: int = 8192,
        max_tokens: int = 512,
        timeout_s: float = 120.0,
        client: ollama.Client | None = None,
    ) -> None:
        self.model_name = model
        self._client = client or ollama.Client(host=host, timeout=timeout_s)
        # num_ctx must be explicit: Ollama silently truncates prompts beyond its default.
        self._options = {"temperature": temperature, "num_ctx": num_ctx, "num_predict": max_tokens}

    def generate(
        self, messages: list[Message], on_token: Callable[[str], None] | None = None
    ) -> str:
        """Return the full answer; if on_token is given, stream tokens to it as they arrive."""
        try:
            if on_token is None:
                response = self._client.chat(
                    model=self.model_name, messages=messages, options=self._options
                )
                return response.message.content or ""
            parts = []
            for piece in self._stream(messages):
                parts.append(piece)
                on_token(piece)
            return "".join(parts)
        except (httpx.ConnectError, ConnectionError) as exc:
            raise GenerationError(
                "cannot reach Ollama — is it running? (open the Ollama app or run `ollama serve`)"
            ) from exc
        except ollama.ResponseError as exc:
            hint = f" — try `ollama pull {self.model_name}`" if exc.status_code == 404 else ""
            raise GenerationError(f"Ollama chat failed: {exc.error}{hint}") from exc

    def _stream(self, messages: list[Message]) -> Iterator[str]:
        for chunk in self._client.chat(
            model=self.model_name, messages=messages, options=self._options, stream=True
        ):
            if chunk.message.content:
                yield chunk.message.content
