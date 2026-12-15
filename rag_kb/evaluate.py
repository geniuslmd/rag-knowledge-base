"""Retrieval evaluation at chunk level, with a random baseline.

Each eval item names its source document and one or more short
``passages`` copied verbatim from it. A retrieved chunk counts as relevant
to a passage if it comes from that source and contains the passage
(whitespace ignored), so the labels survive re-chunking. Per question:

- Recall@k: share of the question's passages found in the top-k chunks
  (a few questions have passages in different chunks, so this is not
  just a hit rate).
- RR@k: 1 / rank of the first relevant chunk in the top k (0 if none);
  MRR@k is its mean.

Next to every score the script prints the expected score of a retriever
that returns k chunks uniformly at random, computed exactly from the
number of chunks and of relevant chunks per question. A passage that no
chunk contains (a typo, or a passage cut in two by the chunker) is an
error, not a silent zero.

Cross-lingual questions are split by whether they share text with the
document, i.e. whether a lexical retriever can match them at all:

- "glossed": the question quotes a term of the document verbatim, e.g. a
  Chinese question with "(checkpointer)" for an English document. Tagged
  in the data (``"gloss": true``); ``is_glossed`` is the rule.
- "shared-kanji": a Chinese question for a Japanese document or the other
  way round that shares a word of two or more Han characters with it
  (梅雨, 温泉, 冬至), which character bigrams match without any
  translation. Tagged as ``"shared_kanji": true``; ``shares_han_word`` is
  the rule.
- "clean": neither. A test checks that these share no BM25 query token
  with their document.

Usage:
    python -m rag_kb.evaluate [--questions eval/questions.json] [-k 4]
                              [--index-dir DIR] [--retriever dense|bm25|hybrid]
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import unicodedata
from collections import defaultdict
from math import comb
from pathlib import Path

from .config import PROJECT_ROOT, RETRIEVERS, Settings, check_k, check_retriever
from .errors import EvalDataError, RagKbError
from .query import positive_int
from .store import Index, load_index

DEFAULT_QUESTIONS = PROJECT_ROOT / "eval" / "questions.json"

_KANA = re.compile(r"[\u3040-\u30ff]")
_HAN = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_LATIN_TERM = re.compile(r"[A-Za-z][A-Za-z0-9_@-]{2,}")
_CJK_TERM = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]{2,}")
_PAREN_TERM = re.compile(r"[（(]([^）)]+)[）)]")
_HAN_PAIR = re.compile(r"(?=([\u3400-\u4dbf\u4e00-\u9fff]{2}))")
SPLITS = (
    "all",
    "same-language",
    "cross-lingual clean",
    "cross-lingual shared-kanji",
    "cross-lingual glossed",
)


def detect_language(text: str) -> str:
    """'ja' if the text has any kana, 'zh' if it has Han but no kana, else 'en'."""
    if _KANA.search(text):
        return "ja"
    if _HAN.search(text):
        return "zh"
    return "en"


def is_glossed(question: str, document: str) -> bool:
    """Does a cross-lingual question quote a term of the document verbatim?

    True if it contains a Latin-script term (3+ characters) that appears as
    a word in the document, if an English question contains a CJK term from
    the document, or if a Chinese/Japanese question about a document in the
    other of the two languages contains a parenthesised term from it. Shared
    Han characters between Chinese and Japanese are not counted as glosses.
    """
    q_lang, d_lang = detect_language(question), detect_language(document)
    if q_lang == d_lang:
        return False
    lowered = document.lower()
    for term in _LATIN_TERM.findall(question):
        if re.search(rf"(?<![a-z0-9]){re.escape(term.lower())}(?![a-z0-9])", lowered):
            return True
    if q_lang == "en":
        return any(term in document for term in _CJK_TERM.findall(question))
    if d_lang != "en":
        return any(term in document for term in _PAREN_TERM.findall(question))
    return False


def shares_han_word(question: str, document: str) -> bool:
    """Does a Chinese/Japanese question share a Han word with a document in the other?

    True if two adjacent Han characters of the question also appear together
    in the document (after NFKC, as in BM25), e.g. 梅雨 or 冬至, which are
    written the same in both languages. Single shared characters are not
    counted: nearly every Chinese/Japanese pair has some, and BM25 queries
    use them only for one-character runs.
    """
    if {detect_language(question), detect_language(document)} != {"zh", "ja"}:
        return False
    question = unicodedata.normalize("NFKC", question)
    document = unicodedata.normalize("NFKC", document)
    return any(pair in document for pair in _HAN_PAIR.findall(question))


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
                "gloss": bool(item.get("gloss", False)),
                "shared_kanji": bool(item.get("shared_kanji", False)),
                # Passages that no single chunk contains together.
                "multi_chunk": len(relevant_sets) > 1
                and not set.intersection(*relevant_sets),
                "recall": recall_at_k(retrieved, relevant_sets),
                "rr": reciprocal_rank(retrieved, relevant),
                "random_recall": random_recall(n_chunks, k, relevant_sets),
                "random_rr": random_reciprocal_rank(n_chunks, k, len(relevant)),
                "retrieved": retrieved,
            }
        )
    for row in rows:
        row["cross_lingual"] = row["q_lang"] != row["doc_lang"]
        for tag in ("gloss", "shared_kanji"):
            if row[tag] and not row["cross_lingual"]:
                raise EvalDataError(
                    f"Same-language question tagged as {tag}: {row['question']!r}"
                )
        row["split"] = (
            "same-language" if not row["cross_lingual"]
            else "cross-lingual glossed" if row["gloss"]
            else "cross-lingual shared-kanji" if row["shared_kanji"]
            else "cross-lingual clean"
        )
    groups = {name: [r for r in rows if name == "all" or r["split"] == name] for name in SPLITS}
    pairs = defaultdict(list)
    for row in rows:
        pairs[f"{row['q_lang']}->{row['doc_lang']}"].append(row)
    return {
        "n": len(rows),
        "k": k,
        "retriever": retriever,
        "n_chunks": n_chunks,
        "n_documents": len(doc_language),
        "n_cross_lingual": sum(r["cross_lingual"] for r in rows),
        "n_multi_chunk": sum(r["multi_chunk"] for r in rows),
        "recall_at_k": _mean([r["recall"] for r in rows]),
        "mrr": _mean([r["rr"] for r in rows]),
        "summary": {name: _summarise(group) for name, group in groups.items()},
        "pairs": {name: _summarise(group) for name, group in sorted(pairs.items())},
        "rows": rows,
    }


def _summarise(group: list[dict]) -> dict:
    return {
        "n": len(group),
        **{m: _mean([r[m] for r in group]) for m in ("recall", "rr", "random_recall", "random_rr")},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("-k", type=positive_int, default=4)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--retriever", choices=RETRIEVERS, default="dense")
    parser.add_argument("-v", "--verbose", action="store_true", help="print every question")
    args = parser.parse_args()
    try:
        result = run_eval(
            Path(args.questions), args.k, index_dir=args.index_dir, retriever=args.retriever
        )
    except RagKbError as exc:
        sys.exit(f"error: {exc}")
    if args.verbose:
        k = result["k"]
        for row in result["rows"]:
            print(
                f"R@{k}={row['recall']:.2f} RR={row['rr']:.2f} "
                f"(random {row['random_recall']:.2f}/{row['random_rr']:.2f}) "
                f"[{row['q_lang']}->{row['doc_lang']}{_tags(row)}] "
                f"{row['question']}\n    -> {row['retrieved']}"
            )
        print()
    print(format_report(result))


def _tags(row: dict) -> str:
    return "".join(f", {tag}" for tag in ("gloss", "shared_kanji") if row[tag])


def format_report(result: dict) -> str:
    """The summary printed by the CLI (also quoted verbatim in eval/README.md)."""
    k = result["k"]
    lines = [
        f"retriever={result['retriever']}, k={k}: {result['n']} questions "
        f"({result['n_cross_lingual']} cross-lingual, "
        f"{result['n_multi_chunk']} with passages in different chunks), "
        f"{result['n_chunks']} chunks from {result['n_documents']} documents"
    ]
    for table in (result["summary"], result["pairs"]):
        lines.append(f"{'subset':<27}{'n':>4}  {'Recall@' + str(k):>15}  {'MRR@' + str(k):>15}")
        for name, s in table.items():
            lines.append(
                f"{name:<27}{s['n']:>4}  "
                f"{s['recall']:.3f} (rnd {s['random_recall']:.3f})  "
                f"{s['rr']:.3f} (rnd {s['random_rr']:.3f})"
            )
        lines.append("")
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    main()
