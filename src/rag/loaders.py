"""Document loaders for PDF, TXT and Markdown files.

Public API:
    load_document(path, base_dir=None) -> list[Document]
    load_directory(directory) -> LoadReport
"""

from __future__ import annotations

import hashlib
import logging
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import NamedTuple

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


# --------------------------------------------------------------------------- PDF tables

_PLACEHOLDER_HEADER = re.compile(r"^Col\d+$")  # pymupdf's name for a missing header cell


def _cell_text(cell: str | None) -> str:
    """Flatten a table cell: wrapped lines joined, hyphenation removed."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", cell or "")
    return re.sub(r"\s+", " ", text).strip()


def table_to_text(header: list[str | None], rows: list[list[str | None]]) -> str:
    """One self-describing line per row: ``Header: value | Header: value | ...``.

    Positional formats (Markdown pipes, aligned columns) make a small LLM count columns,
    which it gets wrong on 5-6 plan comparison tables. Naming the column in every cell
    also keeps each row meaningful when the chunker splits a table across chunks. Rows
    are separated by blank lines so the chunker treats each as a paragraph: rows are
    merged whole into chunks, never cut mid-row or duplicated by overlap.
    """
    names = [_cell_text(h) for h in header]
    names = ["" if _PLACEHOLDER_HEADER.match(n) else n for n in names]
    lines = []
    for row in rows:
        cells = [_cell_text(c) for c in row]
        parts = [
            f"{name}: {value}" if name else value for name, value in zip(names, cells) if value
        ]
        if parts:
            lines.append(" | ".join(parts))
    return "\n\n".join(lines)


# --------------------------------------------------------------------------- PDF headings

_HEADING_SIZE_RATIO = 1.2  # a heading's font is at least this much larger than body text
_MAX_HEADING_CHARS = 120  # longer bold lines are emphasized prose, not headings
_BOLD_FLAG = 16  # pymupdf span flag bit


def _line_style(line: dict) -> tuple[str, float, bool]:
    """(text, font size, all-bold) for one line of ``page.get_text("dict")``."""
    spans = [s for s in line["spans"] if s["text"].strip()]
    text = "".join(s["text"] for s in line["spans"]).strip()
    if not spans:
        return text, 0.0, False
    size = round(max(s["size"] for s in spans), 1)
    bold = all(s["flags"] & _BOLD_FLAG or "bold" in s["font"].lower() for s in spans)
    return text, size, bold


def heading_levels(pdf: pymupdf.Document) -> dict[float, int]:
    """Map heading font sizes to levels (largest = 1) for the whole document.

    A heading is a short, all-bold line whose font is clearly larger than the body text
    (the most common size by character count). Computed per document so levels are
    consistent across pages.
    """
    chars: Counter[float] = Counter()
    bold_sizes: set[float] = set()
    for page in pdf:
        for block in page.get_text("dict")["blocks"]:
            for line in block.get("lines", []):
                text, size, bold = _line_style(line)
                if not text:
                    continue
                chars[size] += len(text)
                if bold and len(text) <= _MAX_HEADING_CHARS:
                    bold_sizes.add(size)
    if not chars:
        return {}
    body = chars.most_common(1)[0][0]
    sizes = sorted((s for s in bold_sizes if s >= body * _HEADING_SIZE_RATIO), reverse=True)
    return {size: level for level, size in enumerate(sizes, start=1)}


def _block_text(block: dict, levels: dict[float, int]) -> tuple[str, list[tuple[int, str]]]:
    """Block text with heading lines emitted as Markdown (``## Title``) for the chunker.

    Consecutive heading lines of the same level (a wrapped heading) are joined.
    """
    out: list[str] = []
    headings: list[tuple[int, str]] = []
    for line in block.get("lines", []):
        text, size, bold = _line_style(line)
        if not text:
            continue
        level = levels.get(size) if bold and len(text) <= _MAX_HEADING_CHARS else None
        if level is None:
            out.append(text)
        elif headings and out and out[-1] == "#" * level + " " + headings[-1][1]:
            headings[-1] = (level, f"{headings[-1][1]} {text}")
            out[-1] = "#" * level + " " + headings[-1][1]
        else:
            headings.append((level, text))
            out.append("#" * level + " " + text)
    return "\n".join(out), headings


_MARGIN = 0.1  # top/bottom fraction of the page where running headers/footers live
_RUNNING_MIN_PAGES = 3


def _margin_key(block: dict, page: pymupdf.Page) -> str | None:
    """Digit-normalized text of a text block in the top/bottom margin, else None."""
    y0, y1 = block["bbox"][1], block["bbox"][3]
    height = page.rect.height
    if block["type"] != 0 or (y1 > height * _MARGIN and y0 < height * (1 - _MARGIN)):
        return None
    text = " ".join(s["text"] for line in block["lines"] for s in line["spans"])
    return re.sub(r"\d+", "#", " ".join(text.split())) or None


def running_blocks(pdf: pymupdf.Document) -> set[str]:
    """Margin blocks repeated on at least half the pages ("Guide | Page 5" footers).

    They carry no content (the page number is in metadata) and otherwise end up as
    footer-only chunks or noise appended to every page's last chunk.
    """
    if pdf.page_count < _RUNNING_MIN_PAGES:
        return set()
    counts: Counter[str] = Counter()
    for page in pdf:
        keys = {_margin_key(b, page) for b in page.get_text("dict")["blocks"]}
        counts.update(k for k in keys if k)
    return {k for k, n in counts.items() if n >= max(_RUNNING_MIN_PAGES, pdf.page_count / 2)}


_MAX_CAPTION_CHARS = 300  # a longer trailing paragraph is body text, not a table caption


class _PageText(NamedTuple):
    text: str
    headings: list[tuple[int, str]]
    starts_with_table: bool
    caption: str | None  # last item if it is a short plain paragraph (may introduce a table)


def _pdf_page_text(
    page: pymupdf.Page, levels: dict[float, int], running: frozenset[str] | set[str] = frozenset()
) -> _PageText:
    """Page text in reading order, plus the headings found on the page.

    Tables: plain ``get_text`` lays them out as whitespace-aligned columns with
    multi-line headers, so a cell can't be matched to its column. Text blocks that fall
    inside a detected table are dropped and the table's linearized rows are inserted at
    its position instead. Blocks are joined as paragraphs so the chunker can split on
    them; heading lines become Markdown headings.
    """
    try:
        tables = page.find_tables().tables
    except Exception as exc:  # noqa: BLE001 - heuristic detection; never lose the page over it
        logger.warning("table detection failed on page %d: %s", page.number + 1, exc)
        tables = []

    rects = [pymupdf.Rect(t.bbox) for t in tables]
    items: list[tuple[float, str, str]] = []  # (y, kind: "text" | "heading" | "table", text)
    headings: list[tuple[int, str]] = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        x0, y0, x1, y1 = block["bbox"]
        center = pymupdf.Point((x0 + x1) / 2, (y0 + y1) / 2)
        if block["type"] != 0 or any(r.contains(center) for r in rects):
            continue
        if _margin_key(block, page) in running:
            continue
        text, block_headings = _block_text(block, levels)
        items.append((block["bbox"][1], "heading" if block_headings else "text", text.strip()))
        headings.extend(block_headings)
    for table, rect in zip(tables, rects):
        # First row is the header. pymupdf's ``header.external`` guess is not used: it
        # mistakes a caption just above a ruled table for the header row.
        header, *body = table.extract() or [[]]
        items.append((rect.y0, "table", table_to_text(header, body).strip()))

    items.sort(key=lambda item: item[0])  # stable: equal y keeps block order
    items = [item for item in items if item[2]]
    last = items[-1] if items else None
    caption = last[2] if last and last[1] == "text" and len(last[2]) <= _MAX_CAPTION_CHARS else None
    return _PageText(
        text="\n\n".join(text for _, _, text in items),
        headings=headings,
        starts_with_table=bool(items) and items[0][1] == "table",
        caption=caption,
    )


def _push_heading(stack: list[tuple[int, str]], level: int, title: str) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, title))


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

        levels = heading_levels(pdf)
        running = running_blocks(pdf)
        stack: list[tuple[int, str]] = []  # headings in effect, carried across pages
        docs: list[Document] = []
        prev_caption: str | None = None
        for page in pdf:
            open_headings = tuple(stack)
            page_text = _pdf_page_text(page, levels, running)
            for level, title in page_text.headings:
                _push_heading(stack, level, title)
            raw = page_text.text
            if page_text.starts_with_table and prev_caption:
                # A table that continues from the previous page: repeat the caption that
                # introduced it ("Example C: three day hospital stay...") or its rows lose
                # their meaning, since chunks never cross pages.
                raw = f"{prev_caption}\n\n{raw}"
            prev_caption = page_text.caption
            text = clean_text(raw, dehyphenate=True)
            if text:
                docs.append(
                    Document(
                        text=text,
                        source=source,
                        file_type="pdf",
                        doc_hash=doc_hash,
                        page=page.number + 1,
                        extra={"total_pages": pdf.page_count},
                        open_headings=open_headings,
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
