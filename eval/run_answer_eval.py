"""End-to-end answer eval: run every question in eval/qa_set.jsonl through the pipeline.

Verdicts (see rag.evaluation):
  correct        answerable: all key facts, no refusal | unanswerable: refused
  hedged         all key facts present but the answer also says "I don't know"
  false_refusal  refused an answerable question
  wrong          answered, but missing key facts
  hallucinated   answered an unanswerable question

Usage:
    uv run python eval/run_answer_eval.py --save
    uv run python eval/run_answer_eval.py --only rec-01,mul-02     # subset by id
"""

from __future__ import annotations

import argparse
import json
import statistics
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

from rag.config import get_settings
from rag.evaluation import grade
from rag.pipeline import RAGPipeline

ROOT = Path(__file__).resolve().parents[1]
QA_PATH = ROOT / "eval" / "qa_set.jsonl"
RESULTS_DIR = ROOT / "eval" / "results"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--only", help="comma-separated item ids")
    parser.add_argument("--label", default="", help="tag stored with saved results")
    args = parser.parse_args()

    items = [json.loads(line) for line in QA_PATH.read_text().splitlines() if line.strip()]
    if args.only:
        wanted = set(args.only.split(","))
        items = [i for i in items if i["id"] in wanted]

    settings = get_settings()
    pipeline = RAGPipeline.from_settings(settings)
    rows = []
    for n, item in enumerate(items, start=1):
        a = pipeline.ask(item["question"])
        verdict = grade(item["answerable"], item["key_facts"], a.text, a.refused)
        evidence_sources = {e["source"] for e in item["evidence"]}
        cited_sources = {c.source for c in a.citations}
        rows.append(
            {
                "id": item["id"],
                "category": item["category"],
                "verdict": verdict,
                "answer": a.text,
                "cited": [c.citation for c in a.citations],
                "cites_evidence": bool(evidence_sources) and evidence_sources <= cited_sources,
                "off_topic": a.off_topic,
                "latency_s": round(a.latency_s, 2),
            }
        )
        mark = "✓" if verdict == "correct" else "✗"
        print(f"[{n:>2}/{len(items)}] {mark} {item['id']:<8} {verdict:<14} {a.latency_s:5.1f}s")

    counts = Counter(r["verdict"] for r in rows)
    answerable = [r for r in rows if r["category"] != "unanswerable"]
    unanswerable = [r for r in rows if r["category"] == "unanswerable"]
    latencies = sorted(r["latency_s"] for r in rows)

    print(f"\nAnswer eval — {len(rows)} questions | {settings.llm_model} | top_k {settings.top_k}")
    print(
        f"  Overall correct: {counts['correct']}/{len(rows)} ({counts['correct'] / len(rows):.0%})"
    )
    if answerable:
        ok = sum(r["verdict"] == "correct" for r in answerable)
        print(
            f"  Answerable correct: {ok}/{len(answerable)} ({ok / len(answerable):.0%})  "
            f"hedged {counts['hedged']}  false_refusal {counts['false_refusal']}  "
            f"wrong {counts['wrong']}"
        )
        cites = sum(r["cites_evidence"] for r in answerable)
        print(f"  Cites the evidence source(s): {cites}/{len(answerable)}")
    if unanswerable:
        ok = sum(r["verdict"] == "correct" for r in unanswerable)
        print(
            f"  Unanswerable correctly refused: {ok}/{len(unanswerable)}  "
            f"(hallucinated {counts['hallucinated']})"
        )
    print(
        f"  Latency: median {statistics.median(latencies):.1f}s, "
        f"p90 {latencies[int(0.9 * (len(latencies) - 1))]:.1f}s"
    )

    by_cat: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_cat[r["category"]].append(r)
    print(f"\n  {'category':<15}{'n':>3}{'correct':>9}")
    for cat, rs in sorted(by_cat.items()):
        ok = sum(r["verdict"] == "correct" for r in rs)
        print(f"  {cat:<15}{len(rs):>3}{ok / len(rs):>9.0%}")

    failures = [r for r in rows if r["verdict"] != "correct"]
    if failures:
        print("\n  Not correct:")
        for r in failures:
            print(f"    {r['id']:<8} {r['verdict']:<14} {r['answer'][:150]!r}")

    if args.save:
        RESULTS_DIR.mkdir(exist_ok=True)
        out = RESULTS_DIR / f"answers-{datetime.now():%Y%m%d-%H%M%S}.json"
        out.write_text(
            json.dumps(
                {
                    "label": args.label,
                    "settings": {k: str(v) for k, v in settings.model_dump().items()},
                    "verdicts": dict(counts),
                    "rows": rows,
                },
                indent=2,
            )
        )
        print(f"\n  Saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
