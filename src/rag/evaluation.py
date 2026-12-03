"""Answer grading for the eval set (no LLM judge — deterministic and free).

An answerable item is CORRECT when the answer contains every key fact and is not a
refusal. An answer that contains the facts but *also* refuses is HEDGED: right information,
wrong behavior (a user is told "I don't know" and then given the answer).
An unanswerable item is CORRECT when the answer is a refusal.
Key facts may list alternatives with "|" ("emergency|emergencies").
"""

from __future__ import annotations

import re
from typing import Literal

Verdict = Literal["correct", "hedged", "wrong", "false_refusal", "hallucinated"]


def normalize(text: str) -> str:
    text = text.lower().replace("’", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)  # 1,236 -> 1236
    text = text.replace("$", "")
    return re.sub(r"\s+", " ", text)


def contains_fact(answer: str, fact: str) -> bool:
    """Case/format-insensitive match on word boundaries ("no" must not match "not")."""
    pattern = re.escape(normalize(fact).strip())
    left = r"(?<![a-z0-9])" if re.match(r"[a-z0-9]", normalize(fact).strip()) else ""
    right = r"(?![a-z0-9])" if re.search(r"[a-z0-9]$", normalize(fact).strip()) else ""
    return re.search(left + pattern + right, normalize(answer)) is not None


def matches_key_fact(answer: str, key_fact: str) -> bool:
    """A key fact may list alternatives separated by "|", e.g. "emergency|emergencies"."""
    return any(contains_fact(answer, alt) for alt in key_fact.split("|"))


def grade(answerable: bool, key_facts: list[str], answer: str, refused: bool) -> Verdict:
    if not answerable:
        return "correct" if refused else "hallucinated"
    has_facts = all(matches_key_fact(answer, f) for f in key_facts)
    if has_facts:
        return "hedged" if refused else "correct"
    return "false_refusal" if refused else "wrong"
