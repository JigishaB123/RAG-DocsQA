"""Core data types shared across the pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal

FileType = Literal["pdf", "txt", "md"]


@dataclass(frozen=True, slots=True)
class Document:
    """A unit of loaded text with provenance.

    PDFs yield one Document per page (so citations can point at a page);
    TXT/MD files yield one Document per file.
    """

    text: str
    source: str  # path relative to the ingest root, e.g. "reports/q3.pdf"
    file_type: FileType
    doc_hash: str  # sha256 of the raw file bytes; identical for all pages of one file
    page: int | None = None  # 1-indexed for PDFs, None for text files
    extra: dict[str, str | int | float | bool] = field(default_factory=dict)
    # PDF pages only: (level, title) headings still in effect from earlier pages, so a
    # page that continues a section (e.g. a table spilling over) keeps its heading path.
    open_headings: tuple[tuple[int, str], ...] = ()

    def metadata(self) -> dict[str, str | int | float | bool]:
        """Flat metadata dict (vector stores like Chroma reject None values)."""
        meta: dict[str, str | int | float | bool] = {
            "source": self.source,
            "file_type": self.file_type,
            "doc_hash": self.doc_hash,
            **self.extra,
        }
        if self.page is not None:
            meta["page"] = self.page
        return meta


@dataclass(frozen=True, slots=True)
class Chunk:
    """A retrievable piece of a Document, small enough to embed and cite."""

    text: str  # raw chunk content, shown to the LLM and in citations
    chunk_id: str  # deterministic: same file + same settings -> same id (idempotent upserts)
    document: Document  # parent, for provenance (source, page, hash)
    chunk_index: int  # position within the parent Document
    heading_path: str = ""  # section breadcrumb, e.g. "Setup > Install"
    # Identifying lines of the section this chunk continues, e.g.
    # "Member ID: M100234 | Subscriber: Priya Natarajan". Empty if the chunk already
    # contains them or the section has none.
    section_context: str = ""

    @property
    def context_header(self) -> str:
        """Where this chunk sits: heading breadcrumb plus section identity, if any."""
        return "\n".join(p for p in (self.heading_path, self.section_context) if p)

    @property
    def text_for_embedding(self) -> str:
        """Text to embed: the header gives the chunk context it may lack on its own."""
        header = self.context_header
        return f"{header}\n\n{self.text}" if header else self.text

    def metadata(self) -> dict[str, str | int | float | bool]:
        meta = self.document.metadata()
        meta["chunk_index"] = self.chunk_index
        if self.heading_path:
            meta["heading_path"] = self.heading_path
        if self.section_context:
            meta["section_context"] = self.section_context
        return meta
