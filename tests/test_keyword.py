from rag.keyword import KeywordIndex, keyword_text, reciprocal_rank_fusion, tokenize
from rag.retriever import Retriever
from rag.store import RetrievedChunk


def chunk(cid: str, text: str, score: float = 0.0, **meta) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=cid, text=text, score=score, metadata={"source": "a.txt", **meta}
    )


CORPUS = [
    chunk("rec1", "Member ID: M100234 | Subscriber: Priya Natarajan\nPlan: Value Silver HMO"),
    chunk("rec2", "Member ID: M100871 | Subscriber: Daniel Ortiz\nPlan: Choice Gold PPO"),
    chunk("prem", "Coverage tier: Family | Value Silver HMO: $1,236"),
    chunk("misc", "Member Services is open Monday through Friday."),
]


# --------------------------------------------------------------------------- tokenize


def test_tokenize_keeps_ids_and_joins_thousands():
    assert tokenize("Member M100234 pays $1,236?") == ["member", "m100234", "pays", "1236"]


def test_tokenize_drops_question_filler_but_keeps_domain_words():
    assert tokenize("What is the copay for my plan") == ["copay", "plan"]


def test_tokenize_keeps_list_commas():
    assert tokenize("1,2,3") == ["1", "2", "3"]  # not a thousands separator


# --------------------------------------------------------------------------- BM25


def test_exact_id_ranks_its_record_first():
    hits = KeywordIndex(CORPUS).search("what is the out of pocket status for member M100234", 3)
    assert hits[0].chunk_id == "rec1"
    assert hits[0].score > 0


def test_number_with_comma_matches_query_without_it():
    assert KeywordIndex(CORPUS).search("family premium 1236", 1)[0].chunk_id == "prem"


def test_no_matching_terms_returns_nothing():
    index = KeywordIndex(CORPUS)
    assert index.search("acupuncture", 5) == []
    assert index.search("what is the", 5) == []  # only stopwords


def test_empty_corpus():
    assert KeywordIndex([]).search("M100234", 5) == []


def test_keyword_text_includes_heading_and_record_identity_when_asked():
    c = chunk("x", "Claim denied.", heading_path="Records", section_context="Member ID: M1")
    assert keyword_text(c) == "Records\nMember ID: M1\nClaim denied."
    assert keyword_text(c, include_heading=False) == "Member ID: M1\nClaim denied."


# --------------------------------------------------------------------------- fusion


def test_rrf_rewards_agreement_and_keeps_single_list_hits():
    a, b, c, d = (chunk(x, x) for x in "abcd")
    fused = reciprocal_rank_fusion([[a, b, c], [d, b]], k=60)

    assert [x.chunk_id for x in fused] == ["b", "a", "d", "c"]
    assert fused[0].score == 1 / 62 + 1 / 62  # rank 2 in both lists


# --------------------------------------------------------------------------- retriever


class StubEmbedder:
    def embed_query(self, text):
        return [0.0]


class StubStore:
    """Vector search 'misses' the ID: returns the record last, below the other chunks."""

    def __init__(self, vector_results, all_chunks):
        self.vector_results = vector_results
        self._all = all_chunks
        self.all_chunks_calls = 0

    def query(self, embedding, top_k, where=None):
        return self.vector_results[:top_k]

    def all_chunks(self):
        self.all_chunks_calls += 1
        return self._all


def make_store():
    ranked = [
        chunk("misc", CORPUS[3].text, 0.80),
        chunk("prem", CORPUS[2].text, 0.78),
        chunk("rec2", CORPUS[1].text, 0.77),
        chunk("rec1", CORPUS[0].text, 0.70),
    ]
    return StubStore(ranked, CORPUS)


def test_hybrid_lifts_exact_id_match_into_top_k():
    question = "Has member M100234 met the out of pocket maximum?"
    vector_only = Retriever(StubEmbedder(), make_store(), top_k=2, min_similarity=0.5)
    hybrid = Retriever(StubEmbedder(), make_store(), top_k=2, min_similarity=0.5, hybrid=True)

    assert "rec1" not in [c.chunk_id for c in vector_only.retrieve(question).chunks]
    assert "rec1" in [c.chunk_id for c in hybrid.retrieve(question).chunks]


def test_hybrid_off_topic_floor_uses_vector_score():
    store = make_store()
    r = Retriever(StubEmbedder(), store, top_k=2, min_similarity=0.9, hybrid=True).retrieve(
        "member M100234"
    )
    assert r.off_topic and r.top_score == 0.80  # BM25 match doesn't rescue an off-topic query


def test_keyword_index_built_once_and_rebuilt_after_invalidate():
    store = make_store()
    r = Retriever(StubEmbedder(), store, top_k=2, min_similarity=0.5, hybrid=True)
    r.retrieve("M100234")
    r.retrieve("Ortiz")
    assert store.all_chunks_calls == 1
    r.invalidate()
    r.retrieve("M100234")
    assert store.all_chunks_calls == 2


def test_vector_only_never_touches_keyword_index():
    store = make_store()
    Retriever(StubEmbedder(), store, top_k=2, min_similarity=0.5).retrieve("M100234")
    assert store.all_chunks_calls == 0
