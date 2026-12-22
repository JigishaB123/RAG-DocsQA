"""Validates eval/qa_set.jsonl against the real documents.

A wrong quote or page silently corrupts every metric computed from the eval set, so the
dataset is tested like code. Requires data/raw/ to contain the Bayview documents.
"""

import json
from functools import cache
from pathlib import Path

import pytest

from rag.chunking import chunk_documents
from rag.config import Settings
from rag.loaders import load_directory

ROOT = Path(__file__).resolve().parents[1]
QA_PATH = ROOT / "eval" / "qa_set.jsonl"
DOCS_DIR = ROOT / "data" / "raw"

CATEGORIES = {
    "fact_lookup",
    "table_lookup",
    "policy_rule",
    "calculation",
    "member_record",
    "multi_doc",
    "unanswerable",
}
REQUIRED = {"id", "category", "question", "answer", "key_facts", "evidence", "answerable"}


def locations(item: dict) -> list[dict]:
    """Every evidence quote including ``alt`` locations (alts inherit ``source``)."""
    return [
        loc
        for e in item["evidence"]
        for loc in [e] + [{"source": e["source"], **alt} for alt in e.get("alt", [])]
    ]


ITEMS = [json.loads(line) for line in QA_PATH.read_text().splitlines() if line.strip()]

pytestmark = pytest.mark.skipif(
    not any(DOCS_DIR.glob("*.pdf")), reason="eval documents not present in data/raw"
)


@cache
def corpus():
    """(documents by (source, page), chunks by source) using current chunk settings."""
    docs = load_directory(DOCS_DIR).documents
    s = Settings()
    chunks = chunk_documents(docs, s.chunk_size, s.chunk_overlap)
    by_page = {(d.source, d.page): d.text for d in docs}
    by_source: dict[str, list[str]] = {}
    for c in chunks:
        by_source.setdefault(c.document.source, []).append(c.text)
    return by_page, by_source


def test_ids_unique_and_schema_valid():
    ids = [i["id"] for i in ITEMS]
    assert len(ids) == len(set(ids))
    for item in ITEMS:
        assert REQUIRED <= item.keys(), item["id"]
        assert item["category"] in CATEGORIES, item["id"]
        assert item["question"].strip() and item["answer"].strip(), item["id"]


def test_answerable_flag_consistent():
    for item in ITEMS:
        unanswerable = item["category"] == "unanswerable"
        assert item["answerable"] is not unanswerable, item["id"]
        if unanswerable:
            assert not item["evidence"] and not item["key_facts"], item["id"]
        else:
            assert item["evidence"] and item["key_facts"], item["id"]


def test_key_facts_present_in_reference_answer():
    for item in ITEMS:
        for fact in item["key_facts"]:
            alts = fact.lower().split("|")
            assert any(a in item["answer"].lower() for a in alts), f"{item['id']}: {fact!r}"


@pytest.mark.parametrize("item", [i for i in ITEMS if i["evidence"]], ids=lambda i: i["id"])
def test_evidence_quotes_exist_in_document_and_page(item):
    by_page, _ = corpus()
    for e in locations(item):
        pages = [
            text
            for (src, page), text in by_page.items()
            if src == e["source"] and (e["page"] is None or page == e["page"])
        ]
        assert pages, f"{item['id']}: no document {e['source']} p.{e['page']}"
        assert any(e["quote"] in t for t in pages), (
            f"{item['id']}: quote not found in {e['source']} p.{e['page']}: {e['quote']!r}"
        )


@pytest.mark.parametrize("item", [i for i in ITEMS if i["evidence"]], ids=lambda i: i["id"])
def test_evidence_quotes_survive_chunking(item):
    """Retrieval hit-rate is measured by quote containment, so a quote split across two
    chunks would make the question unanswerable by construction."""
    _, by_source = corpus()
    for e in locations(item):
        assert any(e["quote"] in c for c in by_source[e["source"]]), (
            f"{item['id']}: quote split across chunks: {e['quote']!r}"
        )
