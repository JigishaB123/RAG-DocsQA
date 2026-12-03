import hashlib
import math
import re
from types import SimpleNamespace

import httpx
import pytest
from typer.testing import CliRunner

from rag import cli
from rag.config import Settings
from rag.generator import GenerationError, OllamaLLM
from rag.pipeline import RAGPipeline
from rag.prompts import (
    REFUSAL,
    build_user_message,
    cited_indices,
    is_refusal,
    load_system_prompt,
)
from rag.retriever import Retriever
from rag.store import ChromaStore, RetrievedChunk

# --------------------------------------------------------------------------- fakes


class BagOfWordsEmbedder:
    """Deterministic: hashed word counts, L2-normalized. Shared words => higher cosine."""

    model_name = "fake-bow"
    DIM = 256

    def __init__(self):
        self.document_calls = 0

    def _vec(self, text: str) -> list[float]:
        v = [0.0] * self.DIM
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.DIM] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        self.document_calls += len(texts)
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class FakeLLM:
    model_name = "fake-llm"

    def __init__(self, reply: str = "The copay is $35 [1]."):
        self.reply = reply
        self.calls: list[list[dict]] = []

    def generate(self, messages, on_token=None):
        self.calls.append(messages)
        if on_token:
            for word in self.reply.split(" "):
                on_token(word + " ")
        return self.reply


def rc(text: str, score: float, source="a.txt", **meta) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=text[:8], text=text, score=score, metadata={"source": source, **meta}
    )


@pytest.fixture
def docs(tmp_path):
    d = tmp_path / "docs"
    d.mkdir()
    (d / "copays.txt").write_text(
        "Primary care visit copay is $35 on the Silver plan.\n\n"
        "Specialist visit copay is $70 on the Silver plan.",
        encoding="utf-8",
    )
    (d / "hours.md").write_text(
        "# Hours\n\nMember Services is open 8 AM to 8 PM.", encoding="utf-8"
    )
    return d


@pytest.fixture
def make_pipeline(tmp_path):
    def _make(llm=None, **overrides):
        config = {
            "chroma_dir": tmp_path / "db",
            "collection": "test_pipeline",
            "min_similarity": 0.2,
            "top_k": 3,
        } | overrides
        settings = Settings(_env_file=None, **config)
        embedder = BagOfWordsEmbedder()
        store = ChromaStore(settings.chroma_dir, settings.collection, embedder.model_name)
        return RAGPipeline(embedder, store, llm or FakeLLM(), settings)

    return _make


# --------------------------------------------------------------------------- prompts


def test_system_prompt_fills_domain_and_refusal(tmp_path):
    p = load_system_prompt("Acme Cafe menu")
    assert "Acme Cafe menu" in p and REFUSAL in p and "{" not in p
    custom = tmp_path / "p.txt"
    custom.write_text("Cafe bot for {domain}. Else say {refusal}")
    assert load_system_prompt("Acme", custom) == f"Cafe bot for Acme. Else say {REFUSAL}"


def test_user_message_numbers_passages_with_provenance():
    msg = build_user_message(
        "What is the copay?",
        [
            rc("Copay $35.", 0.9, "plan.pdf", page=3),
            rc(
                "Claim C1 paid.",
                0.8,
                "rec.txt",
                heading_path="MEMBER RECORD 1",
                section_context="Member ID: M1 | Subscriber: Ann",
            ),
        ],
    )
    assert "[1] Source: plan.pdf, p.3\nCopay $35." in msg
    assert "[2] Source: rec.txt | Section: MEMBER RECORD 1 | About: Member ID: M1" in msg
    assert msg.rstrip().endswith("citing them by number.")


def test_cited_indices_dedupes_and_drops_out_of_range():
    assert cited_indices("A [2] B [1][2] C [9] D [0]", n_chunks=3) == [2, 1]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (REFUSAL, True),
        ("I don’t know based on the provided documents. They only cover 2026.", True),
        ("The copay is $35 [1].", False),
    ],
)
def test_is_refusal(text, expected):
    assert is_refusal(text) is expected


# --------------------------------------------------------------------------- retriever


class StubStore:
    def __init__(self, results):
        self.results = results

    def query(self, embedding, top_k, where=None):
        return self.results[:top_k]


def test_retriever_floor_applies_to_best_match_only():
    results = [rc("a", 0.70), rc("b", 0.40), rc("c", 0.30)]
    r = Retriever(BagOfWordsEmbedder(), StubStore(results), top_k=3, min_similarity=0.55).retrieve(
        "q"
    )
    assert [c.text for c in r.chunks] == ["a", "b", "c"]  # low supporting chunks kept
    assert not r.off_topic and r.top_score == 0.70


def test_retriever_off_topic_returns_no_chunks_but_keeps_candidates():
    r = Retriever(BagOfWordsEmbedder(), StubStore([rc("a", 0.5)]), 3, 0.55).retrieve("q")
    assert r.off_topic and r.chunks == [] and len(r.candidates) == 1


def test_retriever_empty_store():
    r = Retriever(BagOfWordsEmbedder(), StubStore([]), 3, 0.55).retrieve("q")
    assert r.off_topic and r.top_score is None


# --------------------------------------------------------------------------- generator


class FakeOllamaClient:
    def __init__(self, reply="Hello [1]", error=None):
        self.reply, self.error, self.kwargs = reply, error, None

    def chat(self, model, messages, options, stream=False):
        self.kwargs = {"options": options, "stream": stream}
        if self.error:
            raise self.error
        if stream:
            return (
                SimpleNamespace(message=SimpleNamespace(content=w)) for w in ["Hel", "lo", " [1]"]
            )
        return SimpleNamespace(message=SimpleNamespace(content=self.reply))


def test_llm_sets_context_window_explicitly():
    client = FakeOllamaClient()
    OllamaLLM(num_ctx=8192, max_tokens=300, temperature=0.1, client=client).generate([])
    assert client.kwargs["options"] == {"temperature": 0.1, "num_ctx": 8192, "num_predict": 300}


def test_llm_streaming_yields_tokens_and_returns_full_text():
    tokens = []
    out = OllamaLLM(client=FakeOllamaClient()).generate([], on_token=tokens.append)
    assert tokens == ["Hel", "lo", " [1]"] and out == "Hello [1]"


def test_llm_errors_are_actionable():
    with pytest.raises(GenerationError, match="is it running"):
        OllamaLLM(client=FakeOllamaClient(error=httpx.ConnectError("x"))).generate([])


# --------------------------------------------------------------------------- ingest


def test_ingest_is_incremental(make_pipeline, docs):
    p = make_pipeline()
    first = p.ingest(docs)
    assert sorted(first.added) == ["copays.txt", "hours.md"] and first.total_chunks >= 2

    calls_before = p.embedder.document_calls
    second = p.ingest(docs)
    assert sorted(second.unchanged) == ["copays.txt", "hours.md"]
    assert second.chunks_written == 0 and p.embedder.document_calls == calls_before

    (docs / "hours.md").write_text("# Hours\n\nOpen 9 AM to 5 PM.", encoding="utf-8")
    (docs / "copays.txt").unlink()
    (docs / "new.txt").write_text("Dental cleaning is covered twice a year.", encoding="utf-8")
    third = p.ingest(docs)
    assert third.updated == ["hours.md"] and third.added == ["new.txt"]
    assert third.removed == ["copays.txt"]
    assert set(p.store.indexed_sources()) == {"hours.md", "new.txt"}
    texts = [c.text for c in p.store.query(p.embedder.embed_query("hours"), top_k=10)]
    assert not any("8 AM" in t for t in texts), "stale chunks of the old version remain"


def test_ingest_keeps_index_for_file_that_temporarily_fails(make_pipeline, docs):
    p = make_pipeline()
    p.ingest(docs)
    (docs / "copays.txt").write_text("", encoding="utf-8")  # now fails to load (empty)
    report = p.ingest(docs)
    assert "copays.txt" in report.failed and "copays.txt" not in report.removed
    assert "copays.txt" in p.store.indexed_sources()


def test_ingest_rebuild_reembeds_everything(make_pipeline, docs):
    p = make_pipeline()
    p.ingest(docs)
    report = p.ingest(docs, rebuild=True)
    assert sorted(report.added) == ["copays.txt", "hours.md"] and not report.unchanged


# --------------------------------------------------------------------------- ask


def test_ask_answers_with_mapped_citations(make_pipeline, docs):
    llm = FakeLLM("Primary care costs $35 [1]. Ignore [7].")
    p = make_pipeline(llm=llm)
    p.ingest(docs)
    streamed = []
    answer = p.ask("What is the primary care visit copay on Silver?", on_token=streamed.append)

    assert not answer.refused and not answer.off_topic
    assert answer.cited_numbers == [1]
    assert answer.citations[0].source == "copays.txt"
    assert "".join(streamed).strip() == answer.text
    system, user = llm.calls[0]
    assert system["role"] == "system" and "Use ONLY the numbered context" in system["content"]
    assert "Question: What is the primary care visit copay on Silver?" in user["content"]


def test_ask_off_topic_skips_llm(make_pipeline, docs):
    llm = FakeLLM()
    p = make_pipeline(llm=llm, min_similarity=0.99)
    p.ingest(docs)
    answer = p.ask("capital of France?")
    assert answer.off_topic and answer.refused and answer.text == REFUSAL
    assert llm.calls == []


def test_ask_detects_model_refusal(make_pipeline, docs):
    p = make_pipeline(llm=FakeLLM(REFUSAL + " The passages cover copays only."))
    p.ingest(docs)
    answer = p.ask("What is the Diamond plan premium?")
    assert answer.refused and not answer.off_topic and answer.citations == []


# --------------------------------------------------------------------------- cli


def test_cli_ingest_and_ask(monkeypatch, make_pipeline, docs):
    p = make_pipeline()
    monkeypatch.setattr(cli, "_pipeline", lambda: p)
    runner = CliRunner()

    result = runner.invoke(cli.app, ["ingest", str(docs)])
    assert result.exit_code == 0, result.output
    assert "2 added" in result.output

    result = runner.invoke(cli.app, ["ask", "primary care copay?", "--show-context"])
    assert result.exit_code == 0, result.output
    assert "$35 [1]" in result.output and "Sources" in result.output
    assert "Retrieved passages" in result.output


def test_cli_ask_on_empty_index(monkeypatch, make_pipeline):
    monkeypatch.setattr(cli, "_pipeline", lambda: make_pipeline())
    result = CliRunner().invoke(cli.app, ["ask", "anything"])
    assert result.exit_code == 1 and "Index is empty" in result.output
