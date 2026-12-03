import pytest

from rag.models import Chunk, Document
from rag.store import ChromaStore, StoreError


def chunk(source: str, idx: int, text: str, page: int | None = None, doc_hash="h" * 64) -> Chunk:
    ft = "pdf" if page else "txt"
    doc = Document(text=text, source=source, file_type=ft, doc_hash=doc_hash, page=page)
    return Chunk(text=text, chunk_id=f"{source}-{page}-{idx}", document=doc, chunk_index=idx)


# Unit vectors along axes make expected similarities exact.
X, Y, Z = [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]


@pytest.fixture
def store(tmp_path):
    return ChromaStore(tmp_path / "db", "test_docs", embed_model="fake-embed")


def test_query_ranks_by_cosine_similarity(store):
    store.upsert(
        [chunk("a.pdf", 0, "alpha", page=3), chunk("b.txt", 0, "beta"), chunk("c.txt", 0, "gamma")],
        [X, Y, [0.7, 0.7, 0.0]],
    )
    results = store.query(X, top_k=3)

    assert [r.text for r in results] == ["alpha", "gamma", "beta"]
    assert results[0].score == pytest.approx(1.0)
    assert results[1].score == pytest.approx(0.7071, abs=1e-3)
    assert results[2].score == pytest.approx(0.0, abs=1e-6)
    assert results[0].citation == "a.pdf, p.3"
    assert results[1].citation == "c.txt" and results[1].page is None


def test_upsert_is_idempotent(store):
    c = [chunk("a.txt", 0, "v1")]
    store.upsert(c, [X])
    store.upsert(c, [X])
    assert store.count() == 1
    store.upsert([chunk("a.txt", 0, "v2")], [Y])
    assert store.count() == 1
    assert store.query(Y, 1)[0].text == "v2"


def test_delete_source_removes_only_that_file(store):
    store.upsert(
        [chunk("a.txt", 0, "a0"), chunk("a.txt", 1, "a1"), chunk("b.txt", 0, "b0")], [X, Y, Z]
    )
    store.delete_source("a.txt")
    assert store.count() == 1
    assert store.indexed_sources() == {"b.txt": "h" * 64}


def test_where_filter(store):
    store.upsert([chunk("a.txt", 0, "a"), chunk("b.txt", 0, "b")], [X, X])
    [r] = store.query(X, top_k=5, where={"source": "b.txt"})
    assert r.text == "b"


def test_top_k_larger_than_collection_and_empty_store(store):
    assert store.query(X, top_k=5) == []
    store.upsert([chunk("a.txt", 0, "a")], [X])
    assert len(store.query(X, top_k=50)) == 1


def test_persists_across_instances(tmp_path):
    ChromaStore(tmp_path, "persist", "fake-embed").upsert([chunk("a.txt", 0, "a")], [X])
    assert ChromaStore(tmp_path, "persist", "fake-embed").count() == 1


def test_refuses_to_open_with_different_embedding_model(tmp_path):
    ChromaStore(tmp_path, "guarded", embed_model="model-a")
    with pytest.raises(StoreError, match="model-a"):
        ChromaStore(tmp_path, "guarded", embed_model="model-b")


def test_reset_empties_collection(store):
    store.upsert([chunk("a.txt", 0, "a")], [X])
    store.reset()
    assert store.count() == 0


def test_input_validation(store):
    with pytest.raises(StoreError, match="embeddings"):
        store.upsert([chunk("a.txt", 0, "a")], [])
    with pytest.raises(StoreError, match="duplicate"):
        store.upsert([chunk("a.txt", 0, "a"), chunk("a.txt", 0, "a")], [X, X])
