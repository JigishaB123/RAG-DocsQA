"""Split Documents into overlapping, size-bounded Chunks.

Strategy (recursive, structure-first):
  1. Split into sections on headings, tracking a heading breadcrumb:
     Markdown `#` headings for .md; rule-line banners/underlines for .txt.
     Sections about a single entity (a member record, a department) also get their
     identifying "Key: value" lines attached to continuation chunks (`section_lead`).
  2. Split text on the coarsest boundary available — paragraph, then line, then
     sentence, then word — recursing only into pieces that are still too large.
     A single "word" longer than chunk_size is hard-cut as a last resort.
  3. Greedily merge pieces into chunks of at most `chunk_size` characters.
  4. When a chunk boundary falls *inside* a paragraph, start the next chunk with up to
     `chunk_overlap` characters from the end of the previous one, aligned to the coarsest
     boundary available (never mid-word). Boundaries at paragraph breaks get no overlap.

Chunks never cross Document boundaries, so a PDF chunk always maps to exactly one page.

Public API:
    split_text(text, chunk_size, chunk_overlap) -> list[str]
    chunk_document(doc, chunk_size, chunk_overlap) -> list[Chunk]
    chunk_documents(docs, chunk_size, chunk_overlap) -> list[Chunk]
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Iterable

from rag.models import Chunk, Document

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 150

# Coarsest -> finest. Each separator stays attached to the end of the piece before it,
# so "".join(pieces) reproduces the original text exactly.
_SEPARATORS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\n\s*\n"),  # paragraph
    re.compile(r"\n"),  # line
    re.compile(r"(?<=[.!?])\s+"),  # sentence
    re.compile(r"\s+"),  # word
)

_PARAGRAPH_END = re.compile(r"\n\s*\n\s*$")

_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_MD_FENCE = re.compile(r"^\s*(```|~~~)")

# Plain-text rule line: one of = # - * ~ _ repeated 5+ times, nothing else on the line.
_RULE = re.compile(r"^\s*([=#*~_-])\1{4,}\s*$")
_MAX_TITLE_CHARS = 120  # longer lines are prose, not headings

# "Key: value" line, e.g. "Member ID: M100234". Keys are short and capitalized.
_KEY_VALUE = re.compile(r"^([A-Z][A-Za-z0-9 /()'&.,-]{0,40}):\s+(\S.*)$")
_LEAD_MAX_LINES = 2
_LEAD_MAX_VALUE_CHARS = 80  # identity values are labels; longer values are prose


# --------------------------------------------------------------------------- splitting


def _validate(chunk_size: int, chunk_overlap: int) -> None:
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be > 0, got {chunk_size}")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(f"chunk_overlap must be in [0, chunk_size), got {chunk_overlap}")


def _split_keep(text: str, pattern: re.Pattern[str]) -> list[str]:
    pieces, start = [], 0
    for m in pattern.finditer(text):
        if m.end() > start:
            pieces.append(text[start : m.end()])
            start = m.end()
    if start < len(text):
        pieces.append(text[start:])
    return pieces


def _atomize(text: str, size: int, level: int = 0) -> list[str]:
    """Break text into pieces each <= size, using the coarsest boundary that works."""
    if len(text) <= size:
        return [text]
    if level >= len(_SEPARATORS):
        return [text[i : i + size] for i in range(0, len(text), size)]  # hard cut

    pieces = _split_keep(text, _SEPARATORS[level])
    out: list[str] = []
    for piece in pieces:
        if len(piece) <= size:
            out.append(piece)
        else:
            out.extend(_atomize(piece, size, level + 1))
    return out


def _overlap_tail(text: str, overlap: int) -> str:
    """Last <= `overlap` chars of text, starting at the coarsest boundary in the window
    (paragraph > line > sentence > word). Returns "" rather than starting mid-word.
    """
    if overlap <= 0 or len(text) <= overlap:
        return ""
    window = text[-overlap:]
    for boundary in _SEPARATORS:
        m = boundary.search(window)
        if m and window[m.end() :].strip():
            return window[m.end() :]
    return ""


def split_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into stripped, non-empty chunks of at most chunk_size characters."""
    _validate(chunk_size, chunk_overlap)
    if not text.strip():
        return []

    raw_chunks: list[str] = []
    current: list[str] = []
    current_len = 0

    for piece in _atomize(text, chunk_size):
        if current and current_len + len(piece) > chunk_size:
            flushed = "".join(current)
            raw_chunks.append(flushed)
            # Overlap protects text cut mid-paragraph. At a paragraph break nothing is cut,
            # and overlap would only carry orphaned lines of the previous entry (e.g. one
            # provider's "Accepting new patients: No") to the top of the next chunk.
            at_paragraph_break = _PARAGRAPH_END.search(flushed) is not None
            tail = "" if at_paragraph_break else _overlap_tail(flushed, chunk_overlap)
            if tail and len(tail) + len(piece) <= chunk_size:
                current, current_len = [tail], len(tail)
            else:
                current, current_len = [], 0
        current.append(piece)
        current_len += len(piece)

    if current:
        raw_chunks.append("".join(current))

    return [c.strip() for c in raw_chunks if c.strip()]


# --------------------------------------------------------------------------- markdown


class _SectionBuilder:
    """Accumulates body lines under a stack of nested headings."""

    def __init__(self, open_headings: Iterable[tuple[int, str]] = ()) -> None:
        self.sections: list[tuple[str, str]] = []
        self._stack: list[tuple[int, str]] = list(open_headings)  # (level, title); lower = outer
        self._body: list[str] = []

    def line(self, text: str) -> None:
        self._body.append(text)

    def heading(self, level: int, title: str) -> None:
        self._flush()
        while self._stack and self._stack[-1][0] >= level:
            self._stack.pop()
        self._stack.append((level, title))

    def finish(self) -> list[tuple[str, str]]:
        self._flush()
        return self.sections

    def _flush(self) -> None:
        content = "\n".join(self._body).strip()
        if content:
            self.sections.append((" > ".join(t for _, t in self._stack), content))
        self._body.clear()


def markdown_sections(
    text: str, open_headings: Iterable[tuple[int, str]] = ()
) -> list[tuple[str, str]]:
    """Split Markdown into (heading_path, body) pairs.

    heading_path is a breadcrumb like "Install > macOS". Text before the first heading
    gets the path of ``open_headings`` (empty by default). Lines inside fenced code blocks
    are never treated as headings.
    """
    builder = _SectionBuilder(open_headings)
    in_fence = False
    for line in text.split("\n"):
        if _MD_FENCE.match(line):
            in_fence = not in_fence
        heading = None if in_fence else _MD_HEADING.match(line)
        if heading:
            builder.heading(len(heading.group(1)), heading.group(2))
        else:
            builder.line(line)
    return builder.finish()


def _is_title(line: str) -> bool:
    stripped = line.strip()
    return 0 < len(stripped) <= _MAX_TITLE_CHARS and not _RULE.match(line)


def _opens_banner(lines: list[str], i: int) -> bool:
    return (
        i + 2 < len(lines)
        and bool(_RULE.match(lines[i]))
        and _is_title(lines[i + 1])
        and bool(_RULE.match(lines[i + 2]))
    )


def text_sections(text: str) -> list[tuple[str, str]]:
    """Split plain text into (heading_path, body) pairs using rule-line headings.

    Recognized heading styles (rule = one of = # - * ~ _ repeated 5+ times):
      banner     rule / title / rule      e.g. =====\\nSECTION 1. ELIGIBILITY\\n=====
      underline  title / rule (= or -)    title must follow a blank line or start of text

    Nesting follows the order in which styles first appear (as in reStructuredText):
    the first style seen is the outermost level. Rule lines that are not part of a
    heading are dividers and are dropped — they carry no meaning but add embedding noise.
    """
    lines = text.split("\n")
    builder = _SectionBuilder()
    styles: list[str] = []  # first-seen order defines nesting depth

    i = 0
    while i < len(lines):
        rule = _RULE.match(lines[i])
        nxt = lines[i + 1] if i + 1 < len(lines) else ""
        after = _RULE.match(lines[i + 2]) if i + 2 < len(lines) else None
        under = _RULE.match(nxt)

        if rule and _is_title(nxt) and after:
            style, title, i = f"banner{rule.group(1)}", nxt.strip(), i + 3
        elif (
            _is_title(lines[i])
            and under
            and under.group(1) in "=-"
            and (i == 0 or not lines[i - 1].strip())
            and not _opens_banner(lines, i + 1)  # that rule belongs to the next banner
        ):
            style, title, i = f"underline{under.group(1)}", lines[i].strip(), i + 2
        else:
            if not rule:
                builder.line(lines[i])
            i += 1
            continue

        if style not in styles:
            styles.append(style)
        builder.heading(styles.index(style), title)

    return builder.finish()


# --------------------------------------------------------------------------- section identity


def section_lead(body: str) -> str:
    """Identifying "Key: value" lines that open a section about a single entity.

    Returns up to 2 lines joined by " | " (e.g. "Member ID: M100234 | Subscriber: Priya
    Natarajan"), or "" when the section has no clear single identity:

    - the opening block isn't "Key: value" lines (prose, numbered rules), or
    - any opening key repeats within the section — it's a *list* of entities (a provider
      directory), and labeling every chunk with the first entity would mislead retrieval, or
    - the values are sentences (a glossary of "Term: definition").
    """
    lines = [line.strip() for line in body.split("\n")]
    key_counts = Counter(m.group(1) for line in lines if (m := _KEY_VALUE.match(line)))

    block: list[re.Match[str]] = []
    for line in lines:
        if not line:
            if block:
                break
            continue
        match = _KEY_VALUE.match(line)
        if not match:
            break
        block.append(match)

    if not block or any(key_counts[m.group(1)] > 1 for m in block):
        return ""

    lead: list[str] = []
    for match in block[:_LEAD_MAX_LINES]:
        value = match.group(2).strip()
        if len(value) > _LEAD_MAX_VALUE_CHARS or value.endswith("."):
            break
        lead.append(match.group(0).strip())
    return " | ".join(lead)


# --------------------------------------------------------------------------- documents


def _chunk_id(doc: Document, index: int) -> str:
    """Stable id: changes only if the file's path, content, page, or position changes."""
    source_key = hashlib.sha1(doc.source.encode()).hexdigest()[:8]
    return f"{source_key}-{doc.doc_hash[:12]}-p{doc.page or 0}-c{index}"


def chunk_document(
    doc: Document,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    _validate(chunk_size, chunk_overlap)
    if doc.file_type == "md":
        sections = markdown_sections(doc.text)
    elif doc.file_type == "txt":
        sections = text_sections(doc.text)
    else:  # PDF page: the loader emits font-detected headings as Markdown
        sections = markdown_sections(doc.text, doc.open_headings)

    chunks: list[Chunk] = []
    for heading_path, body in sections:
        # PDF pages are layout units, not sections about one entity.
        lead = section_lead(body) if doc.file_type != "pdf" else ""
        for text in split_text(body, chunk_size, chunk_overlap):
            index = len(chunks)
            # Only continuation chunks need it; the opening chunk already says who it's about.
            has_identity = not lead or all(part in text for part in lead.split(" | "))
            chunks.append(
                Chunk(
                    text=text,
                    chunk_id=_chunk_id(doc, index),
                    document=doc,
                    chunk_index=index,
                    heading_path=heading_path,
                    section_context="" if has_identity else lead,
                )
            )
    return chunks


def chunk_documents(
    docs: Iterable[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Chunk]:
    return [c for doc in docs for c in chunk_document(doc, chunk_size, chunk_overlap)]
