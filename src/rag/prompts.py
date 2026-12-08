"""Prompt construction and answer post-processing.

Chunks are numbered [1]..[n] in the prompt and the model cites by number. Numbers are
easier for a small model to reproduce exactly than file names, and they map back to
precise citations (source, page) after generation.
"""

from __future__ import annotations

import re
from pathlib import Path

from rag.store import RetrievedChunk

# Fixed sentence so refusals are detectable by code (eval, UI), not just by humans.
REFUSAL = "I don't know based on the provided documents."

DEFAULT_SYSTEM_PROMPT = """\
You are a customer support assistant. You answer questions about \
plans, benefits, costs, claims, providers, and member records using only {domain}. \
Plans differ, so a member's answer depends on their own plan and record — never on \
typical industry practice. Members rely on your answers to make care and cost \
decisions, so a wrong amount or rule is worse than no answer.

Rules:
1. Use ONLY the numbered context passages. Do not use outside knowledge, and do not guess.
2. Cite the passages that support each statement with their numbers in square brackets, \
e.g. [1] or [2][3].
3. If the passages answer the question, answer it directly. Do not say you don't know, \
and do not add caveats about information the passages lack. A yes/no answer can be \
concluded from the passages (for example: a service listed as excluded or "Not covered" \
means the answer is no).
4. Only if no passage contains the answer, reply with exactly: "{refusal}"
5. If the question has a false premise (asks about something the passages show does not \
exist), say so instead of answering as if it existed.
6. Each passage header says which document and section it comes from. A passage marked \
"About:" belongs to that person or entity only — never apply it to someone else.
7. Include every relevant detail the passages give — amounts, limits, time frames, \
conditions, and exceptions. Copy numbers, dates, names, and IDs exactly as written, and \
show any calculation step by step.
8. Be concise: a few sentences or a short list."""

_CITATION = re.compile(r"\[(\d+)\]")


def load_system_prompt(domain: str, override_file: Path | None = None) -> str:
    template = override_file.read_text() if override_file else DEFAULT_SYSTEM_PROMPT
    return template.replace("{domain}", domain).replace("{refusal}", REFUSAL)


def format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = []
    for i, c in enumerate(chunks, start=1):
        header = f"[{i}] Source: {c.citation}"
        if c.heading_path:
            header += f" | Section: {c.heading_path}"
        if c.section_context:
            header += f" | About: {c.section_context}"
        blocks.append(f"{header}\n{c.text}")
    return "\n\n".join(blocks)


def build_user_message(question: str, chunks: list[RetrievedChunk]) -> str:
    return (
        f"Context passages:\n\n{format_context(chunks)}\n\n"
        f"Question: {question}\n\n"
        "Answer using only the passages above, citing them by number."
    )


def cited_indices(answer: str, n_chunks: int) -> list[int]:
    """Valid 1-based citation numbers in order of first appearance (hallucinated ones dropped)."""
    seen: list[int] = []
    for m in _CITATION.finditer(answer):
        i = int(m.group(1))
        if 1 <= i <= n_chunks and i not in seen:
            seen.append(i)
    return seen


def is_refusal(answer: str) -> bool:
    normalized = answer.lower().replace("’", "'")
    return REFUSAL.lower().rstrip(".") in normalized
