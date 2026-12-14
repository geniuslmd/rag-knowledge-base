"""Retrieval evaluation at chunk level, with a random baseline.

Each eval item names its source document and one or more short
``passages`` copied verbatim from it. A retrieved chunk counts as relevant
to a passage if it comes from that source and contains the passage
(whitespace ignored), so the labels survive re-chunking. Per question:

- Recall@k: share of the question's passages found in the top-k chunks.
- RR@k: 1 / rank of the first relevant chunk in the top k (0 if none);
  MRR@k is its mean.

Next to every score the script prints the expected score of a retriever
that returns k chunks uniformly at random, computed exactly from the
number of chunks and of relevant chunks per question. A passage that no
chunk contains (a typo, or a passage cut in two by the chunker) is an
error, not a silent zero.

Usage:
    python -m rag_kb.evaluate [--questions eval/questions.json] [-k 4] [--index-dir DIR]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from math import comb
from pathlib import Path

from .config import PROJECT_ROOT, RETRIEVERS, Settings, check_k, check_retriever
from .errors import EvalDataError, RagKbError
from .query import positive_int
from .store import Index, load_index

DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.json"

_KANA = re.compile(r"[぀-ヿ]")
_HAN = re.compile(r"[㐀-䶿一-鿿]")


def detect_language(text: str) -> str:
    """'ja' if the text has any kana, 'zh' if it has Han but no kana, else 'en'."""
    if _KANA.search(text):
        return "ja"
    if _HAN.search(text):
        return "zh"
    return "en"


def squash(text: str) -> str:
    return re.sub(r"\s+", "", text)


def recall_at_k(retrieved: list[str], relevant_per_passage: list[set[str]]) -> float:
    """Share of passages with at least one relevant chunk among ``retrieved``."""
    if not relevant_per_passage:
        return 0.0
    found = sum(1 for relevant in relevant_per_passage if relevant & set(retrieved))
    return found / len(relevant_per_passage)


def reciprocal_rank(retrieved: list[str], relevant: set[str]) -> float:
    """1 / rank of the first relevant chunk (0 if none is retrieved)."""
    for rank, chunk_id in enumerate(retrieved, start=1):
        if chunk_id in relevant:
            return 1.0 / rank
    return 0.0


def random_recall(n_chunks: int, k: int, relevant_per_passage: list[set[str]]) -> float:
    """Expected Recall@k when k of n_chunks chunks are drawn uniformly at random."""
    if not relevant_per_passage:
        return 0.0
    misses = [comb(n_chunks - len(r), k) / comb(n_chunks, k) for r in relevant_per_passage]
    return sum(1 - m for m in misses) / len(misses)


def random_reciprocal_rank(n_chunks: int, k: int, n_relevant: int) -> float:
    """Expected RR@k for a uniformly random ranking of n_chunks chunks."""
    expected, p_none_yet = 0.0, 1.0
    for rank in range(1, min(k, n_chunks) + 1):
        p_here = n_relevant / (n_chunks - rank + 1)
        expected += p_none_yet * p_here / rank
        p_none_yet *= 1 - p_here
    return expected


def _index_chunks(index: Index) -> list[dict]:
    return [
        {"id": d.id, "source": d.metadata.get("source", "?"), "text": squash(d.page_content)}
        for d in index.chunks()
    ]


def _relevant_sets(item: dict, chunks: list[dict]) -> list[set[str]]:
    sets = []
    for passage in item["passages"]:
        needle = squash(passage)
        ids = {c["id"] for c in chunks if c["source"] == item["source"] and needle in c["text"]}
        if not ids:
            raise EvalDataError(
                f"No chunk of {item['source']} contains the passage {passage!r} "
                f"(question: {item['question']!r}). Fix the passage, or shorten it "
                "if the chunker split it."
            )
        sets.append(ids)
    return sets


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def run_eval(
    questions_path: Path, k: int, index_dir: Path | None = None, retriever: str = "dense"
) -> dict:
    check_k(k)
    check_retriever(retriever)
    with load_index(index_dir or Settings.from_env().index_dir) as index:
        return _run(index, questions_path, k, retriever)


def _run(index: Index, questions_path: Path, k: int, retriever: str) -> dict:
    chunks = _index_chunks(index)
    n_chunks = len(chunks)
    doc_language = {
        source: detect_language(" ".join(c["text"] for c in chunks if c["source"] == source))
        for source in {c["source"] for c in chunks}
    }
    items = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows = []
    for item in items:
        if item["source"] not in doc_language:
            raise EvalDataError(f"Source {item['source']!r} is not in the index.")
        relevant_sets = _relevant_sets(item, chunks)
        relevant = set().union(*relevant_sets)
        retrieved = [doc.id for doc in index.search(item["question"], k, retriever)]
        rows.append(
            {
                "question": item["question"],
                "q_lang": detect_language(item["question"]),
                "doc_lang": doc_language[item["source"]],
                "recall": recall_at_k(retrieved, relevant_sets),
                "rr": reciprocal_rank(retrieved, relevant),
                "random_recall": random_recall(n_chunks, k, relevant_sets),
                "random_rr": random_reciprocal_rank(n_chunks, k, len(relevant)),
                "retrieved": retrieved,
            }
        )
    for row in rows:
        row["cross_lingual"] = row["q_lang"] != row["doc_lang"]
    groups = {
        "all": rows,
        "same-language": [r for r in rows if not r["cross_lingual"]],
        "cross-lingual": [r for r in rows if r["cross_lingual"]],
    }
    summary = {
        name: {
            "n": len(group),
            **{
                metric: _mean([r[metric] for r in group])
                for metric in ("recall", "rr", "random_recall", "random_rr")
            },
        }
        for name, group in groups.items()
    }
    return {
        "n": len(rows),
        "k": k,
        "n_chunks": n_chunks,
        "n_documents": len(doc_language),
        "n_cross_lingual": summary["cross-lingual"]["n"],
        "recall_at_k": summary["all"]["recall"],
        "mrr": summary["all"]["rr"],
        "summary": summary,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("-k", type=positive_int, default=4)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--retriever", choices=RETRIEVERS, default="dense")
    args = parser.parse_args()
    try:
        result = run_eval(
            Path(args.questions), args.k, index_dir=args.index_dir, retriever=args.retriever
        )
    except RagKbError as exc:
        sys.exit(f"error: {exc}")
    k = result["k"]
    for row in result["rows"]:
        print(
            f"R@{k}={row['recall']:.2f} RR={row['rr']:.2f} "
            f"(random {row['random_recall']:.2f}/{row['random_rr']:.2f}) "
            f"[{row['q_lang']}->{row['doc_lang']}] {row['question']}\n"
            f"    -> {row['retrieved']}"
        )
    print(
        f"\n{result['n']} questions ({result['n_cross_lingual']} cross-lingual), "
        f"{result['n_chunks']} chunks from {result['n_documents']} documents, k={k}"
    )
    print(f"{'subset':<15}{'n':>4}  {'Recall@' + str(k):>15}  {'MRR@' + str(k):>15}")
    for name, s in result["summary"].items():
        print(
            f"{name:<15}{s['n']:>4}  "
            f"{s['recall']:.3f} (rnd {s['random_recall']:.3f})  "
            f"{s['rr']:.3f} (rnd {s['random_rr']:.3f})"
        )


if __name__ == "__main__":
    main()
