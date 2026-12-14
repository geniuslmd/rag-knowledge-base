"""Retrieval evaluation on a small built-in question set.

Computes Recall@k and MRR by hand (no ragas, no API key). Each eval item
names the source file(s) that should be retrieved for its question.

Usage:
    python -m rag_kb.evaluate [--questions eval/questions.json] [-k 4] [--index-dir DIR]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from . import config
from .store import load_store, retrieve

DEFAULT_QUESTIONS = config.PROJECT_ROOT / "eval" / "questions.json"


def recall_at_k(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    """Fraction of expected sources present in the retrieved list."""
    if not expected_sources:
        return 0.0
    hits = len(set(expected_sources) & set(retrieved_sources))
    return hits / len(expected_sources)


def reciprocal_rank(retrieved_sources: list[str], expected_sources: list[str]) -> float:
    """1 / rank of the first retrieved source that is expected (0 if none)."""
    expected = set(expected_sources)
    for rank, source in enumerate(retrieved_sources, start=1):
        if source in expected:
            return 1.0 / rank
    return 0.0


def run_eval(questions_path: Path, k: int, index_dir: Path | None = None) -> dict:
    store = load_store(index_dir)
    items = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    recalls, rrs = [], []
    rows = []
    for item in items:
        docs = retrieve(store, item["question"], k)
        retrieved = [doc.metadata.get("source", "?") for doc in docs]
        r = recall_at_k(retrieved, item["expected_sources"])
        rr = reciprocal_rank(retrieved, item["expected_sources"])
        recalls.append(r)
        rrs.append(rr)
        rows.append((item["question"], r, rr, retrieved))
    return {
        "n": len(items),
        "k": k,
        "recall_at_k": sum(recalls) / len(recalls) if recalls else 0.0,
        "mrr": sum(rrs) / len(rrs) if rrs else 0.0,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("-k", type=int, default=config.TOP_K)
    parser.add_argument("--index-dir", type=Path, default=None)
    args = parser.parse_args()
    result = run_eval(Path(args.questions), args.k, index_dir=args.index_dir)
    for question, r, rr, retrieved in result["rows"]:
        print(f"recall={r:.2f} rr={rr:.2f}  {question}  -> {retrieved}")
    print(
        f"\n{result['n']} questions, k={result['k']}: "
        f"Recall@{result['k']} = {result['recall_at_k']:.3f}, "
        f"MRR = {result['mrr']:.3f}"
    )


if __name__ == "__main__":
    main()
