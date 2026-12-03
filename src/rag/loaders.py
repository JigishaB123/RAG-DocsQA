"""Document loaders for PDF, TXT and Markdown files.

Public API:
    load_document(path, base_dir=None) -> list[Document]
    load_directory(directory) -> LoadReport
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf

from rag.models import Document, FileType

logger = logging.getLogger(__name__)

SUPPORTED_EXTENSIONS: dict[str, FileType] = {
    ".pdf": "pdf",
    ".txt": "txt",
    ".md": "md",
    ".markdown": "md",
}


class LoaderError(Exception):
    """Raised when a file cannot be loaded (unsupported, encrypted, corrupt, ...)."""


@dataclass
class LoadReport:
    """Result of loading a directory: documents plus per-file failures."""

    documents: list[Document] = field(default_factory=list)
    loaded_files: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)  # source -> reason


# --------------------------------------------------------------------------- helpers


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def clean_text(text: str, *, dehyphenate: bool = False) -> str:
    """Normalize whitespace without destroying paragraph structure.

    Paragraph breaks (blank lines) are preserved because the chunker splits on them.
    """
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace(" ", " ").replace("﻿", "")
    if dehyphenate:
        # "experi-\nment" -> "experiment" (PDF line-wrap hyphenation)
        text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)  # collapse runs of spaces/tabs
    text = re.sub(r" *\n *", "\n", text)  # trim spaces around newlines
    text = re.sub(r"\n{3,}", "\n\n", text)  # at most one blank line
    return text.strip()


def _read_text_file(path: Path) -> str:
    raw = path.read_bytes()
    for encoding in ("utf-8-sig", "utf-8"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            continue
    logger.warning("%s is not valid UTF-8; decoding as cp1252 with replacement", path)
    return raw.decode("cp1252", errors="replace")


def _source_name(path: Path, base_dir: Path | None) -> str:
    if base_dir is not None:
        try:
            return path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            pass
    return path.name


# --------------------------------------------------------------------------- loaders


def load_pdf(path: Path, source: str, doc_hash: str) -> list[Document]:
    """One Document per non-empty page; page numbers are 1-indexed."""
    try:
        pdf = pymupdf.open(path)
    except Exception as exc:  # pymupdf raises several types for corrupt files
        raise LoaderError(f"cannot open PDF: {exc}") from exc

    with pdf:
        if pdf.needs_pass:
            raise LoaderError("PDF is password-protected")

        docs: list[Document] = []
        for page in pdf:
            text = clean_text(page.get_text("text", sort=True), dehyphenate=True)
            if text:
                docs.append(
                    Document(
                        text=text,
                        source=source,
                        file_type="pdf",
                        doc_hash=doc_hash,
                        page=page.number + 1,
                        extra={"total_pages": pdf.page_count},
                    )
                )

        if not docs:
            raise LoaderError(
                f"no extractable text across {pdf.page_count} page(s) "
                "(likely a scanned PDF; OCR is not supported yet)"
            )
        return docs


def _load_plain(file_type: FileType) -> Callable[[Path, str, str], list[Document]]:
    def loader(path: Path, source: str, doc_hash: str) -> list[Document]:
        text = clean_text(_read_text_file(path))
        if not text:
            raise LoaderError("file is empty")
        return [Document(text=text, source=source, file_type=file_type, doc_hash=doc_hash)]

    return loader


load_text = _load_plain("txt")
load_markdown = _load_plain("md")  # heading structure is left intact for the chunker

_LOADERS: dict[FileType, Callable[[Path, str, str], list[Document]]] = {
    "pdf": load_pdf,
    "txt": load_text,
    "md": load_markdown,
}


# --------------------------------------------------------------------------- public API


def load_document(path: str | Path, base_dir: str | Path | None = None) -> list[Document]:
    """Load a single file. Raises LoaderError on any failure."""
    path = Path(path)
    if not path.is_file():
        raise LoaderError(f"not a file: {path}")

    file_type = SUPPORTED_EXTENSIONS.get(path.suffix.lower())
    if file_type is None:
        raise LoaderError(f"unsupported file type: {path.suffix or '(none)'}")

    source = _source_name(path, Path(base_dir) if base_dir else None)
    return _LOADERS[file_type](path, source, file_sha256(path))


def load_directory(directory: str | Path) -> LoadReport:
    """Recursively load all supported files. One bad file never aborts the batch."""
    directory = Path(directory)
    if not directory.is_dir():
        raise LoaderError(f"not a directory: {directory}")

    report = LoadReport()
    for path in sorted(directory.rglob("*")):
        rel = path.relative_to(directory)
        if not path.is_file() or any(part.startswith(".") for part in rel.parts):
            continue  # skip hidden files/dirs such as .gitkeep, .DS_Store
        source = rel.as_posix()
        if path.suffix.lower() not in SUPPORTED_EXTENSIONS:
            report.skipped[source] = f"unsupported file type: {path.suffix or '(none)'}"
            continue
        try:
            docs = load_document(path, base_dir=directory)
        except LoaderError as exc:
            logger.warning("skipping %s: %s", source, exc)
            report.skipped[source] = str(exc)
            continue
        report.documents.extend(docs)
        report.loaded_files.append(source)

    logger.info(
        "loaded %d file(s) into %d document(s); skipped %d",
        len(report.loaded_files),
        len(report.documents),
        len(report.skipped),
    )
    return report
