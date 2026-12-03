from types import SimpleNamespace

import httpx
import ollama
import pytest

from rag.embeddings import Embedder, EmbeddingError, OllamaEmbedder


class FakeClient:
    """Records calls; returns a 3-dim vector per input encoding its length."""

    def __init__(self, error: Exception | None = None, drop_one: bool = False):
        self.calls: list[list[str]] = []
        self.error = error
        self.drop_one = drop_one

    def embed(self, model, input):
        self.calls.append(list(input))
        if self.error:
            raise self.error
        vecs = [[float(len(t)), 0.0, 1.0] for t in input]
        return SimpleNamespace(embeddings=vecs[:-1] if self.drop_one else vecs)


def test_satisfies_protocol():
    assert isinstance(OllamaEmbedder(client=FakeClient()), Embedder)


def test_nomic_uses_document_and_query_prefixes():
    client = FakeClient()
    emb = OllamaEmbedder(model="nomic-embed-text", client=client)
    emb.embed_documents(["chunk"])
    emb.embed_query("question")
    assert client.calls == [["search_document: chunk"], ["search_query: question"]]


def test_unknown_model_gets_no_prefix():
    client = FakeClient()
    OllamaEmbedder(model="some-other-model", client=client).embed_query("q")
    assert client.calls == [["q"]]


def test_batches_and_preserves_order():
    client = FakeClient()
    emb = OllamaEmbedder(model="plain", batch_size=2, client=client)
    vectors = emb.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert [len(c) for c in client.calls] == [2, 2, 1]
    assert [v[0] for v in vectors] == [1, 2, 3, 4, 5]


def test_empty_input_makes_no_call():
    client = FakeClient()
    assert OllamaEmbedder(client=client).embed_documents([]) == []
    assert client.calls == []


@pytest.mark.parametrize(
    ("error", "match"),
    [
        (httpx.ConnectError("refused"), "is it running"),
        (ConnectionError("refused"), "is it running"),
        (ollama.ResponseError("model not found", 404), "ollama pull nomic-embed-text"),
    ],
)
def test_backend_errors_become_actionable(error, match):
    emb = OllamaEmbedder(model="nomic-embed-text", client=FakeClient(error=error))
    with pytest.raises(EmbeddingError, match=match):
        emb.embed_query("q")


def test_count_mismatch_detected():
    with pytest.raises(EmbeddingError, match="expected 2"):
        OllamaEmbedder(client=FakeClient(drop_one=True)).embed_documents(["a", "b"])


# --------------------------------------------------------------------------- live


@pytest.mark.integration
def test_live_ollama_semantic_similarity():
    emb = OllamaEmbedder()
    try:
        q = emb.embed_query("How much does a dental cleaning cost?")
    except EmbeddingError as exc:
        pytest.skip(str(exc))
    related, unrelated = emb.embed_documents(
        ["Preventive dental care such as cleanings is covered at 100%.", "The office is in Boston."]
    )

    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b, strict=True))
        return dot / (sum(x * x for x in a) ** 0.5 * sum(y * y for y in b) ** 0.5)

    assert len(q) == 768
    assert cos(q, related) > cos(q, unrelated)
