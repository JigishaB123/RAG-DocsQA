"""Evaluate retrieval quality against eval/qa_set.jsonl.

A question is a hit@k when *every* evidence quote appears in some top-k chunk from the
cited source (multi-doc questions need all their evidence to be answerable).

Also calibrates the "I don't know" threshold: compares the top-1 similarity of
answerable vs. unanswerable questions and reports the threshold that best separates them.

Usage:
    uv run python eval/run_eval.py              # uses the existing index in data/chroma
    uv run python eval/run_eval.py --save       # also write eval/results/retrieval-<ts>.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from rag.config import get_settings
from rag.embeddings import OllamaEmbedder
from rag.retriever import Retriever
from rag.store import ChromaStore, RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]
QA_PATH = ROOT / "eval" / "qa_set.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"
KS = (1, 3, 5, 10)
SEARCH_DEPTH = 20


def evidence_locations(evidence: dict) -> list[dict]:
    """The evidence plus its ``alt`` locations (same fact stated elsewhere; any one counts).
    An alt inherits ``source`` unless it names its own."""
    return [evidence] + [{"source": evidence["source"], **alt} for alt in evidence.get("alt", [])]


def evidence_rank(evidence: dict, results: list[RetrievedChunk]) -> int | None:
    for rank, r in enumerate(results, start=1):
        if any(
            r.source == loc["source"] and loc["quote"] in r.text
            for loc in evidence_locations(evidence)
        ):
            return rank
    return None


def best_threshold(pos: list[float], neg: list[float]) -> tuple[float, float]:
    """Threshold maximizing balanced accuracy of 'answer if top score >= t'."""
    candidates = sorted(set(pos + neg))
    best = (0.0, 0.0)
    for t in candidates:
        tpr = sum(s >= t for s in pos) / len(pos)
        tnr = sum(s < t for s in neg) / len(neg)
        bal = (tpr + tnr) / 2
        if bal > best[1]:
            best = (t, bal)
    return best


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true", help="write results JSON")
    args = parser.parse_args()

    s = get_settings()
    items = [json.loads(line) for line in QA_PATH.read_text().splitlines() if line.strip()]
    embedder = OllamaEmbedder(s.embed_model, s.ollama_host, s.embed_batch_size)
    store = ChromaStore(s.chroma_dir, s.collection, s.embed_model)
    if store.count() == 0:
        raise SystemExit("Index is empty — ingest documents first.")
    # Same retrieval path as `rag ask` (vector or hybrid per settings), but ranked deeper and
    # with no off-topic floor, so ranks beyond top_k and the score stats are visible.
    retriever = Retriever(
        embedder,
        store,
        top_k=SEARCH_DEPTH,
        min_similarity=-1.0,
        hybrid=s.hybrid,
        hybrid_candidates=max(SEARCH_DEPTH, s.hybrid_candidates),
        rrf_k=s.rrf_k,
        keyword_headings=s.keyword_headings,
    )

    rows = []
    t0 = time.perf_counter()
    for item in items:
        retrieval = retriever.retrieve(item["question"])
        results = retrieval.candidates
        ranks = [evidence_rank(e, results) for e in item["evidence"]]
        full_rank = None if (not ranks or None in ranks) else max(ranks)
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "answerable": item["answerable"],
                "evidence_ranks": ranks,
                "rank": full_rank,  # rank at which ALL evidence has been retrieved
                "top_score": round(retrieval.top_score, 4) if results else None,  # vector
                "top_citations": [r.citation for r in results[:3]],
            }
        )
    latency_ms = (time.perf_counter() - t0) / len(items) * 1000

    answerable = [r for r in rows if r["answerable"]]
    hit = {k: sum(r["rank"] is not None and r["rank"] <= k for r in answerable) for k in KS}
    mrr = statistics.mean(1 / r["rank"] if r["rank"] else 0 for r in answerable)

    print(
        f"\nRetrieval eval — {len(answerable)} answerable, {len(rows) - len(answerable)} "
        f"unanswerable | chunks indexed: {store.count()} | "
        f"{'hybrid (BM25 + vector)' if s.hybrid else 'vector'} | {latency_ms:.0f} ms/query\n"
    )
    print(
        "  "
        + "  ".join(f"hit@{k}={hit[k] / len(answerable):.0%}" for k in KS)
        + f"  MRR={mrr:.3f}\n"
    )

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in answerable:
        by_cat[r["category"]].append(r)
    print(f"  {'category':<15}{'n':>3}{'hit@1':>8}{'hit@5':>8}")
    for cat, rs in sorted(by_cat.items()):
        h1 = sum(r["rank"] == 1 for r in rs) / len(rs)
        h5 = sum(r["rank"] is not None and r["rank"] <= 5 for r in rs) / len(rs)
        print(f"  {cat:<15}{len(rs):>3}{h1:>8.0%}{h5:>8.0%}")

    misses = [r for r in answerable if r["rank"] is None or r["rank"] > 5]
    if misses:
        print("\n  Misses (not all evidence in top 5):")
        for r in misses:
            print(f"    {r['id']:<8} ranks={r['evidence_ranks']}  top={r['top_citations'][0]}")

    pos = [r["top_score"] for r in answerable]
    neg = [r["top_score"] for r in rows if not r["answerable"]]
    if neg:
        t, bal = best_threshold(pos, neg)
        print(
            "\n  Top-1 similarity  answerable: "
            f"min={min(pos):.3f} median={statistics.median(pos):.3f} | "
            f"unanswerable: max={max(neg):.3f} median={statistics.median(neg):.3f}"
        )
        refused = sum(p < s.min_similarity for p in pos)
        print(
            f"  Current RAG_MIN_SIMILARITY={s.min_similarity}: refuses {refused}/{len(pos)} "
            f"answerable, catches {sum(n < s.min_similarity for n in neg)}/{len(neg)} unanswerable"
        )
        print(f"  Best separating threshold ≈ {t:.3f} (balanced accuracy {bal:.0%})")

    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"retrieval-{datetime.now():%Y%m%d-%H%M%S}.json"
        summary = {
            "settings": {k: str(v) for k, v in s.model_dump().items()},
            "hit_at_k": {k: hit[k] / len(answerable) for k in KS},
            "mrr": mrr,
            "latency_ms": latency_ms,
            "rows": rows,
        }
        out.write_text(json.dumps(summary, indent=2))
        print(f"\n  Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
