"""Typed settings, loaded from environment variables (prefix RAG_) and .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RAG_", env_file=".env", extra="ignore")

    # Ollama
    ollama_host: str = "http://localhost:11434"
    llm_model: str = "qwen2.5:7b-instruct"
    embed_model: str = "nomic-embed-text"
    embed_batch_size: int = Field(32, gt=0)
    request_timeout_s: float = Field(120.0, gt=0)

    # Storage
    docs_dir: Path = Path("data/raw")
    chroma_dir: Path = Path("data/chroma")
    collection: str = Field("docs", min_length=3, max_length=512)

    # Chunking
    chunk_size: int = Field(800, gt=0)
    chunk_overlap: int = Field(150, ge=0)

    # Retrieval. Values chosen from eval/run_eval.py results — see CLAUDE.md "Evaluation".
    top_k: int = Field(8, gt=0)  # 8 vs 5: hit 87% -> 91%, multi-doc 1/4 -> 3/4
    # Floor for clearly off-topic questions only (skip the LLM). Lowest answerable top-1
    # score in the eval is 0.635; "capital of France" scores 0.544. It cannot detect
    # on-topic-but-unanswerable questions — the grounded prompt handles those.
    min_similarity: float = Field(0.55, ge=-1.0, le=1.0)
    # Hybrid search: BM25 keyword results fused with vector results (reciprocal rank
    # fusion). Catches exact identifiers (member IDs) that embeddings ignore.
    hybrid: bool = True  # eval: MRR 0.736 -> 0.805, answers 42 -> 45/51
    hybrid_candidates: int = Field(20, gt=0)  # results taken from each list before fusion
    rrf_k: int = Field(60, gt=0)  # RRF damping constant; 60 is the standard value
    keyword_headings: bool = True  # index heading paths in BM25 (as for embeddings)

    # Generation
    temperature: float = Field(0.1, ge=0.0, le=2.0)
    # Ollama silently truncates prompts beyond its default context (2-4K tokens).
    llm_num_ctx: int = Field(8192, ge=2048)
    max_answer_tokens: int = Field(512, gt=0)

    # Domain profile: lets the same code serve a different document set without edits.
    domain: str = "the provided documents"  # e.g. "Bayview Shield Health Plans documents"
    system_prompt_file: Path | None = None  # full override of the built-in system prompt

    @model_validator(mode="after")
    def _overlap_smaller_than_chunk(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError("chunk_overlap must be smaller than chunk_size")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
