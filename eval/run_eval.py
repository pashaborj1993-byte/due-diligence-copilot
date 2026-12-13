"""Retrieval evaluation: compares BM25-only, dense-only, hybrid (RRF) and
hybrid + rerank on a labelled question set. A passage counts as relevant if it
contains one of the labelled phrases. Runs offline, no API key needed.

    python eval/run_eval.py            # heuristic reranker
    python eval/run_eval.py --claude   # Claude reranker (needs ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from ddcopilot.docs import load_corpus  # noqa: E402
from ddcopilot.pipeline import expand_with_glossary  # noqa: E402
from ddcopilot.retrieval import ClaudeReranker, HeuristicReranker, HybridIndex, fuse  # noqa: E402


def first_hit(hits, phrases):
    for rank, h in enumerate(hits, 1):
        if any(p.lower() in h.chunk.text.lower() for p in phrases):
            return rank
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--claude", action="store_true")
    args = ap.parse_args()
    qs = [json.loads(line) for line in (ROOT / "eval" / "questions.jsonl").read_text().splitlines() if line.strip()]
    index = HybridIndex(load_corpus(ROOT / "data" / "nordwerk"))
    if args.claude:
        from ddcopilot.llm import ClaudeLLM
        reranker = ClaudeReranker(ClaudeLLM())
    else:
        reranker = HeuristicReranker()
    systems = {
        "bm25": lambda q: index.search(q, k=args.k, mode="bm25"),
        "dense": lambda q: index.search(q, k=args.k, mode="dense"),
        "hybrid (RRF)": lambda q: index.search(q, k=args.k),
        f"hybrid + {reranker.name} rerank": lambda q: reranker.rerank(q, index.search(q, k=20), args.k),
        f"+ query expansion + rerank": lambda q: reranker.rerank(
            " ".join(expand_with_glossary(q)), fuse([index.search(x, k=20) for x in expand_with_glossary(q)], 20), args.k),
    }
    print(f"{len(qs)} questions, {len(index.chunks)} chunks, k={args.k}\n")
    print(f"{'system':<32}{'hit@k':>8}{'MRR':>8}")
    results = {}
    for name, fn in systems.items():
        ranks = [first_hit(fn(q["q"]), q["relevant"]) for q in qs]
        hit = sum(r is not None for r in ranks) / len(qs)
        mrr = sum(1 / r for r in ranks if r) / len(qs)
        results[name] = {"hit@k": round(hit, 3), "mrr": round(mrr, 3)}
        print(f"{name:<32}{hit:>8.2f}{mrr:>8.2f}")
    return results


if __name__ == "__main__":
    main()
