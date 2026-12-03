import itertools
import re

import pytest

from rag.chunking import (
    chunk_document,
    chunk_documents,
    markdown_sections,
    section_lead,
    split_text,
    text_sections,
)
from rag.models import Document


def doc(text: str, file_type="txt", source="a.txt", page=None, doc_hash="h" * 64) -> Document:
    return Document(text=text, source=source, file_type=file_type, doc_hash=doc_hash, page=page)


def words(text: str) -> list[str]:
    return re.findall(r"\S+", text)


SENTENCES = " ".join(f"Sentence number {i} talks about topic {i % 7}." for i in range(200))
PARAGRAPHS = "\n\n".join(
    " ".join(f"Para {p} sentence {s} has some filler words." for s in range(6)) for p in range(30)
)


# --------------------------------------------------------------------------- split_text


@pytest.mark.parametrize("text", [SENTENCES, PARAGRAPHS])
@pytest.mark.parametrize(("size", "overlap"), [(800, 150), (300, 50), (200, 0)])
def test_chunks_respect_size_and_are_non_empty(text, size, overlap):
    chunks = split_text(text, size, overlap)
    assert len(chunks) > 1
    assert all(0 < len(c) <= size for c in chunks)
    assert all(c == c.strip() for c in chunks)


@pytest.mark.parametrize("text", [SENTENCES, PARAGRAPHS])
def test_no_content_lost_and_order_preserved(text):
    chunks = split_text(text, 300, 60)
    # Remove each chunk's overlap prefix by walking the original word stream in order.
    original, pos = words(text), 0
    for chunk in chunks:
        cw = words(chunk)
        # chunk must be a contiguous run of the original, starting at or before `pos`
        start = next(
            i for i in range(max(0, pos - len(cw)), pos + 1) if original[i : i + len(cw)] == cw
        )
        pos = start + len(cw)
    assert pos == len(original)


def test_overlap_repeats_tail_of_previous_chunk():
    chunks = split_text(SENTENCES, 300, 80)
    for prev, nxt in itertools.pairwise(chunks):
        first_word = words(nxt)[0]
        assert first_word in words(prev)[-15:], "next chunk should start inside prev's tail"


def test_overlap_starts_at_sentence_boundary_when_possible():
    chunks = split_text(SENTENCES, 300, 100)
    assert all(c.startswith("Sentence") for c in chunks[1:])


def test_zero_overlap_has_no_repetition():
    chunks = split_text(SENTENCES, 300, 0)
    assert sum(len(words(c)) for c in chunks) == len(words(SENTENCES))


def test_prefers_paragraph_boundaries():
    text = "A" * 100 + "\n\n" + "B" * 100 + "\n\n" + "C" * 100
    assert split_text(text, 210, 0) == ["A" * 100 + "\n\n" + "B" * 100, "C" * 100]


def test_short_text_single_chunk_and_blank_text_none():
    assert split_text("Just a short note.") == ["Just a short note."]
    assert split_text("   \n\n ") == []


def test_overlong_word_is_hard_cut():
    chunks = split_text("x" * 250, 100, 10)
    assert [len(c) for c in chunks] == [100, 100, 50]


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_params(size, overlap):
    with pytest.raises(ValueError):
        split_text("text", size, overlap)


# --------------------------------------------------------------------------- markdown


def test_markdown_sections_build_heading_breadcrumbs():
    md = (
        "Preamble text.\n\n"
        "# Guide\n\nIntro.\n\n"
        "## Install\n\nRun pip.\n\n"
        "### macOS\n\nUse uv.\n\n"
        "## Usage\n\nCall it.\n\n"
        "# Appendix ##\n\nExtra."
    )
    assert markdown_sections(md) == [
        ("", "Preamble text."),
        ("Guide", "Intro."),
        ("Guide > Install", "Run pip."),
        ("Guide > Install > macOS", "Use uv."),
        ("Guide > Usage", "Call it."),
        ("Appendix", "Extra."),
    ]


def test_markdown_ignores_hashes_inside_code_fences():
    md = "# Real\n\n```bash\n# just a comment\necho hi\n```\n\nAfter."
    [(path, body)] = markdown_sections(md)
    assert path == "Real"
    assert "# just a comment" in body and "After." in body


def test_markdown_empty_sections_dropped():
    assert markdown_sections("# A\n## B\n\nBody.") == [("A > B", "Body.")]


# --------------------------------------------------------------------------- documents


def test_md_chunks_carry_heading_path_and_embedding_context():
    d = doc("# Setup\n\nInstall the tool.\n\n# Usage\n\nRun it.", file_type="md", source="g.md")
    chunks = chunk_document(d)
    assert [(c.heading_path, c.text) for c in chunks] == [
        ("Setup", "Install the tool."),
        ("Usage", "Run it."),
    ]
    assert chunks[0].text_for_embedding == "Setup\n\nInstall the tool."
    assert chunks[0].metadata()["heading_path"] == "Setup"


def test_txt_headings_are_not_parsed():
    [chunk] = chunk_document(doc("# not a heading in txt\n\nbody"))
    assert chunk.heading_path == "" and chunk.text.startswith("# not")
    assert "heading_path" not in chunk.metadata()


def test_pdf_chunk_keeps_page_metadata():
    d = doc(SENTENCES, file_type="pdf", source="r.pdf", page=7)
    chunks = chunk_document(d, 300, 50)
    assert all(c.metadata()["page"] == 7 and c.metadata()["source"] == "r.pdf" for c in chunks)
    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunk_ids_deterministic_and_unique_across_pages_and_files():
    pages = [doc(SENTENCES, "pdf", "r.pdf", page=p) for p in (1, 2)]
    other = doc(SENTENCES, "pdf", "copy.pdf", page=1)  # identical content, different path
    run1 = chunk_documents([*pages, other], 300, 50)
    run2 = chunk_documents([*pages, other], 300, 50)

    ids = [c.chunk_id for c in run1]
    assert ids == [c.chunk_id for c in run2]
    assert len(ids) == len(set(ids))


def test_chunk_ids_change_when_content_changes():
    a = chunk_document(doc("Some text.", doc_hash="a" * 64))[0].chunk_id
    b = chunk_document(doc("Some text!", doc_hash="b" * 64))[0].chunk_id
    assert a != b


# --------------------------------------------------------------------------- plain-text banners

BANNER = "=" * 50
HASHES = "#" * 68


def test_text_banner_sections_equals_and_hashes():
    txt = (
        f"DOC TITLE\nIntro line.\n\n{BANNER}\nSECTION 1. ELIGIBILITY\n{BANNER}\n\nWho can enroll.\n\n"
        f"{BANNER}\nSECTION 2. ENROLLMENT\n{BANNER}\nOpen enrollment."
    )
    assert text_sections(txt) == [
        ("", "DOC TITLE\nIntro line."),
        ("SECTION 1. ELIGIBILITY", "Who can enroll."),
        ("SECTION 2. ENROLLMENT", "Open enrollment."),
    ]
    recs = f"{HASHES}\nMEMBER RECORD 1\n{HASHES}\nMember ID: M1\n{HASHES}\nMEMBER RECORD 2\n{HASHES}\nMember ID: M2"
    assert text_sections(recs) == [
        ("MEMBER RECORD 1", "Member ID: M1"),
        ("MEMBER RECORD 2", "Member ID: M2"),
    ]


def test_text_nesting_follows_first_seen_style():
    txt = (
        f"{BANNER}\nPART A\n{BANNER}\n\nCardiology\n----------\nDr. Heart.\n\n"
        f"Oncology\n--------\nDr. Onc.\n\n{BANNER}\nPART B\n{BANNER}\nDental."
    )
    assert text_sections(txt) == [
        ("PART A > Cardiology", "Dr. Heart."),
        ("PART A > Oncology", "Dr. Onc."),
        ("PART B", "Dental."),
    ]


def test_text_underline_heading_requires_preceding_blank_line():
    # "still prose" follows a non-blank line, so the dashes are a divider, not an underline
    txt = "Title\n=====\nBody line one\nstill prose\n-----\nmore."
    assert text_sections(txt) == [("Title", "Body line one\nstill prose\nmore.")]


def test_text_stray_dividers_dropped_and_long_lines_not_titles():
    long_line = "x " * 80
    txt = f"Para one.\n\n*****\n\nPara two,\nline two.\n{BANNER}\n{long_line}\n{BANNER}\nEnd."
    [(path, body)] = text_sections(txt)
    assert path == ""
    assert "*****" not in body and BANNER not in body
    assert body.startswith("Para one.") and body.endswith("End.")


def test_text_without_rules_is_single_section():
    assert text_sections("Just text.\n\nMore text.") == [("", "Just text.\n\nMore text.")]


def test_txt_chunks_never_span_banner_sections():
    body = "Line about this department. " * 10
    txt = "\n".join(f"{BANNER}\nDEPT {i:02d}\n{BANNER}\n{body}" for i in range(1, 6))
    chunks = chunk_document(doc(txt, file_type="txt"), 400, 80)
    for c in chunks:
        assert c.heading_path.startswith("DEPT ")
        assert "DEPT" not in c.text  # titles live in heading_path, not mixed into bodies
    assert {c.heading_path for c in chunks} == {f"DEPT {i:02d}" for i in range(1, 6)}


def test_line_before_banner_is_not_mistaken_for_underline_heading():
    txt = f"Intro.\n\nShort line.\n{BANNER}\nSECTION 1\n{BANNER}\nBody."
    assert text_sections(txt) == [("", "Intro.\n\nShort line."), ("SECTION 1", "Body.")]


# --------------------------------------------------------------------------- section identity

RECORD = (
    "Member ID: M100234\nSubscriber: Priya Natarajan\nDate of birth: March 8, 1992\n\n"
    + "\n".join(
        f"Claim C{i} | Jan {i}, 2026 | Office visit | Member paid $35 copay | Paid"
        for i in range(1, 25)
    )
)


def test_section_lead_single_entity_record():
    assert section_lead(RECORD) == "Member ID: M100234 | Subscriber: Priya Natarajan"


def test_section_lead_none_for_list_of_entities():
    providers = (
        "Provider: Dr. A\nNPI: 1\nNote: Can be a primary dentist.\n\nProvider: Dr. B\nNPI: 2"
    )
    assert section_lead(providers) == ""


def test_section_lead_none_for_glossary_definitions():
    glossary = "Allowed amount: The maximum amount the plan pays.\nCopay: A fixed dollar amount."
    assert section_lead(glossary) == ""


def test_section_lead_none_for_prose_or_numbered_rules():
    assert section_lead("1.1 Who can enroll\nEmployees who work 30 hours.") == ""
    assert section_lead("Plain prose paragraph.\n\nAnother.") == ""


def test_section_lead_stops_at_sentence_value():
    body = "Head: Brian Choi, Manager\nHours: Monday to Friday. Closed Sundays.\nPhone: 1.800"
    assert section_lead(body) == "Head: Brian Choi, Manager"


def test_continuation_chunks_carry_section_identity():
    txt = f"{BANNER}\nMEMBER RECORD 1\n{BANNER}\n{RECORD}\n{BANNER}\nMEMBER RECORD 2\n{BANNER}\nMember ID: M2\nSubscriber: Bob"
    chunks = chunk_document(doc(txt, file_type="txt"), 400, 50)
    rec1 = [c for c in chunks if c.heading_path == "MEMBER RECORD 1"]
    assert len(rec1) > 2

    first, *rest = rec1
    assert first.section_context == ""  # already contains the identity lines
    assert all(
        c.section_context == "Member ID: M100234 | Subscriber: Priya Natarajan" for c in rest
    )
    assert all("M100234" not in c.text for c in rest)  # the context is what makes them findable
    assert rest[0].text_for_embedding.startswith(
        "MEMBER RECORD 1\nMember ID: M100234 | Subscriber: Priya Natarajan\n\n"
    )
    assert rest[0].metadata()["section_context"].startswith("Member ID: M100234")
    assert "section_context" not in first.metadata()
    # identity never leaks across sections
    rec2 = [c for c in chunks if c.heading_path == "MEMBER RECORD 2"]
    assert all("M100234" not in c.text_for_embedding for c in rec2)


def test_pdf_chunks_get_no_section_context():
    chunks = chunk_document(doc("Plan ID: X\n" + SENTENCES, file_type="pdf", page=1), 300, 50)
    assert all(c.section_context == "" for c in chunks)


def test_no_overlap_when_split_falls_on_paragraph_break():
    entries = [
        f"Provider: Dr. {name}\nSpecialty: Medicine\nAccepting new patients: {ans}\nLanguages: English"
        for name, ans in [("Alpha", "Yes"), ("Beta", "No"), ("Gamma", "Yes"), ("Delta", "No")]
    ]
    chunks = split_text("\n\n".join(entries), 200, 80)
    # every chunk starts with a complete entry; no orphaned "Accepting new patients" lines
    assert all(c.startswith("Provider: Dr.") for c in chunks)
    assert sum(len(words(c)) for c in chunks) == sum(len(words(e)) for e in entries)


def test_overlap_still_applies_inside_long_paragraph():
    chunks = split_text(SENTENCES, 300, 80)  # one paragraph, split at sentences
    assert words(chunks[1])[0] in words(chunks[0])[-15:]
