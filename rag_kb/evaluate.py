"""Retrieval evaluation at chunk level, with a random baseline.

Each eval item names its source document and one or more short
``passages`` copied verbatim from it. A retrieved chunk counts as relevant
to a passage if it comes from that source and contains the passage
(whitespace ignored), so the labels survive re-chunking. Per question:

- Hit@k: 1 if any relevant chunk is in the top k, else 0.
- Recall@k: share of the question's passages found in the top-k chunks.
  It equals Hit@k except for the few questions whose passages are in
  different chunks.
- RR@k: 1 / rank of the first relevant chunk in the top k (0 if none);
  MRR@k is its mean.

Next to every score the script prints the expected score of a retriever
that returns k chunks uniformly at random, computed exactly from the
number of chunks and of relevant chunks per question. A passage that no
chunk contains (a typo, or a passage cut in two by the chunker) is an
error, not a silent zero.

The split table gives a 95% interval per column, one method each: the
exact Clopper-Pearson interval for Hit@k (a proportion), and a percentile
bootstrap over questions with a fixed seed for MRR@k. Recall@k is shown
without an interval.

``--compare`` pairs two retrievers on the same questions: for Hit@k the
wins, losses and ties with an exact two-sided sign test, and for MRR@k
the mean difference with a bootstrap interval and an exact two-sided
paired permutation (sign-flip) test. Overlapping intervals of two
retrievers do not mean "no difference"; the paired tests answer that.
No correction for multiple comparisons is applied.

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
                              [--fusion-depth N] [--compare RETRIEVER]
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import unicodedata
from collections import defaultdict
from math import comb, lcm
from pathlib import Path

from .bm25 import tokenize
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
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 0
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


def lexical_overlap(question: str, text: str) -> float:
    """Share of the question's BM25 query tokens, English stopwords removed, found in ``text``.

    A measure of how much the question was worded like its answer: BM25 can
    only score tokens that the relevant text contains.
    """
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    terms = set(tokenize(question, query=True)) - ENGLISH_STOP_WORDS
    if not terms:
        return 0.0
    return len(terms & set(tokenize(text))) / len(terms)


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


def random_hit(n_chunks: int, k: int, n_relevant: int) -> float:
    """Probability that k chunks drawn at random include a relevant one."""
    return 1 - comb(n_chunks - n_relevant, k) / comb(n_chunks, k)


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


def bootstrap_ci(
    values: list[float],
    level: float = 0.95,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
) -> tuple[float, float]:
    """Percentile-bootstrap interval for the mean of ``values``.

    Resamples the values (one per question) with replacement, with a fixed
    seed so that the report is reproducible. With few questions the
    percentile interval tends to be too narrow, and it has zero width when
    all values are equal.
    """
    n = len(values)
    if n == 0:
        return (0.0, 0.0)
    rng = random.Random(seed)
    means = sorted(
        sum(values[int(rng.random() * n)] for _ in range(n)) / n for _ in range(resamples)
    )
    tail = (1 - level) / 2
    return means[int(tail * resamples)], means[math.ceil((1 - tail) * resamples) - 1]


def _binomial_cdf(successes: int, n: int, p: float) -> float:
    return sum(comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(successes + 1))


def clopper_pearson(successes: int, n: int, level: float = 0.95) -> tuple[float, float]:
    """Exact (Clopper-Pearson) interval for a binomial proportion, by bisection."""
    tail = (1 - level) / 2

    def lower_bound(x: int) -> float:
        # The p at which P(X >= x) = tail; P(X >= x) grows with p.
        if x == 0:
            return 0.0
        low, high = 0.0, 1.0
        for _ in range(60):
            mid = (low + high) / 2
            if 1 - _binomial_cdf(x - 1, n, mid) > tail:
                high = mid
            else:
                low = mid
        return (low + high) / 2

    # The upper bound for x successes is 1 - the lower bound for n - x failures.
    return lower_bound(successes), 1 - lower_bound(n - successes)


def sign_test(wins: int, losses: int) -> float:
    """Exact two-sided sign test p-value (ties dropped)."""
    n = wins + losses
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return min(1.0, 2 * tail)


def paired_permutation_test(diffs: list[float], k: int) -> float:
    """Exact two-sided sign-flip permutation p-value for a mean difference.

    Under the null, each paired difference is equally likely to have either
    sign. RR@k values are multiples of 1 / lcm(1..k), so the differences are
    scaled to integers and the distribution of their signed sum is counted
    exactly.
    """
    scale = lcm(*range(1, k + 1))
    magnitudes = [abs(round(d * scale)) for d in diffs if round(d * scale)]
    observed = abs(sum(round(d * scale) for d in diffs))
    counts = {0: 1}
    for m in magnitudes:
        nxt: dict[int, int] = defaultdict(int)
        for total, ways in counts.items():
            nxt[total + m] += ways
            nxt[total - m] += ways
        counts = nxt
    extreme = sum(ways for total, ways in counts.items() if abs(total) >= observed)
    return extreme / 2 ** len(magnitudes)


def run_eval(
    questions_path: Path,
    k: int,
    index_dir: Path | None = None,
    retriever: str = "dense",
    fusion_depth: int | None = None,
) -> dict:
    check_k(k)
    check_retriever(retriever)
    with load_index(index_dir or Settings.from_env().index_dir) as index:
        return _run(index, questions_path, k, retriever, fusion_depth)


def _run(
    index: Index, questions_path: Path, k: int, retriever: str, fusion_depth: int | None
) -> dict:
    chunks = _index_chunks(index)
    n_chunks = len(chunks)
    doc_language = {
        source: detect_language(" ".join(c["text"] for c in chunks if c["source"] == source))
        for source in {c["source"] for c in chunks}
    }
    doc_text: dict[str, str] = defaultdict(str)
    for doc in index.chunks():
        doc_text[doc.metadata.get("source", "?")] += doc.page_content + "\n"
    items = json.loads(Path(questions_path).read_text(encoding="utf-8"))
    rows = []
    for item in items:
        if item["source"] not in doc_language:
            raise EvalDataError(f"Source {item['source']!r} is not in the index.")
        relevant_sets = _relevant_sets(item, chunks)
        relevant = set().union(*relevant_sets)
        retrieved = [doc.id for doc in index.search(item["question"], k, retriever, fusion_depth)]
        rows.append(
            {
                "question": item["question"],
                "q_lang": detect_language(item["question"]),
                "doc_lang": doc_language[item["source"]],
                "gloss": bool(item.get("gloss", False)),
                "shared_kanji": bool(item.get("shared_kanji", False)),
                # Passages that no single chunk contains together.
                "multi_chunk": len(relevant_sets) > 1 and not set.intersection(*relevant_sets),
                "hit": float(bool(relevant & set(retrieved))),
                "recall": recall_at_k(retrieved, relevant_sets),
                "rr": reciprocal_rank(retrieved, relevant),
                "random_hit": random_hit(n_chunks, k, len(relevant)),
                "random_recall": random_recall(n_chunks, k, relevant_sets),
                "random_rr": random_reciprocal_rank(n_chunks, k, len(relevant)),
                "overlap_passage": lexical_overlap(item["question"], " ".join(item["passages"])),
                "overlap_document": lexical_overlap(item["question"], doc_text[item["source"]]),
                "overlap_best_other": max(
                    (
                        lexical_overlap(item["question"], t)
                        for d, t in doc_text.items()
                        if d != item["source"]
                    ),
                    default=0.0,
                ),
                "retrieved": retrieved,
            }
        )
    for row in rows:
        row["cross_lingual"] = row["q_lang"] != row["doc_lang"]
        for tag in ("gloss", "shared_kanji"):
            if row[tag] and not row["cross_lingual"]:
                raise EvalDataError(f"Same-language question tagged as {tag}: {row['question']!r}")
        row["split"] = (
            "same-language"
            if not row["cross_lingual"]
            else "cross-lingual glossed"
            if row["gloss"]
            else "cross-lingual shared-kanji"
            if row["shared_kanji"]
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
        "fusion_depth": (fusion_depth or k) if retriever == "hybrid" else None,
        "n_chunks": n_chunks,
        "n_documents": len(doc_language),
        "n_cross_lingual": sum(r["cross_lingual"] for r in rows),
        "n_multi_chunk": sum(r["multi_chunk"] for r in rows),
        "recall_at_k": _mean([r["recall"] for r in rows]),
        "mrr": _mean([r["rr"] for r in rows]),
        "summary": {name: _summarise(group, with_ci=True) for name, group in groups.items()},
        "pairs": {name: _summarise(group) for name, group in sorted(pairs.items())},
        "rows": rows,
    }


_METRICS = (
    "hit",
    "recall",
    "rr",
    "random_hit",
    "random_recall",
    "random_rr",
    "overlap_passage",
    "overlap_document",
    "overlap_best_other",
)


def _summarise(group: list[dict], with_ci: bool = False) -> dict:
    summary = {"n": len(group), **{m: _mean([r[m] for r in group]) for m in _METRICS}}
    if with_ci:
        hits = sum(r["hit"] for r in group)
        summary["hit_ci"] = clopper_pearson(int(hits), len(group)) if group else (0.0, 0.0)
        summary["rr_ci"] = bootstrap_ci([r["rr"] for r in group])
    return summary


def compare(result: dict, baseline: dict) -> dict:
    """Per split, paired differences result - baseline with exact tests."""
    by_question = {r["question"]: r for r in baseline["rows"]}
    if set(by_question) != {r["question"] for r in result["rows"]}:
        raise EvalDataError("Compared runs must score the same questions.")
    table = {}
    for name in SPLITS:
        rows = [r for r in result["rows"] if name == "all" or r["split"] == name]
        hit_diffs = [r["hit"] - by_question[r["question"]]["hit"] for r in rows]
        rr_diffs = [r["rr"] - by_question[r["question"]]["rr"] for r in rows]
        wins, losses = hit_diffs.count(1.0), hit_diffs.count(-1.0)
        table[name] = {
            "n": len(rows),
            "hit": _mean(hit_diffs),
            "wins": wins,
            "losses": losses,
            "ties": len(rows) - wins - losses,
            "hit_p": sign_test(wins, losses),
            "rr": _mean(rr_diffs),
            "rr_ci": bootstrap_ci(rr_diffs),
            "rr_p": paired_permutation_test(rr_diffs, result["k"]),
        }
    return {
        "retriever": _label(result),
        "baseline": _label(baseline),
        "k": result["k"],
        "splits": table,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate retrieval quality.")
    parser.add_argument("--questions", default=str(DEFAULT_QUESTIONS))
    parser.add_argument("-k", type=positive_int, default=4)
    parser.add_argument("--index-dir", type=Path, default=None)
    parser.add_argument("--retriever", choices=RETRIEVERS, default="dense")
    parser.add_argument(
        "--fusion-depth",
        type=positive_int,
        default=None,
        help="hybrid only: candidates per list to fuse (default: k)",
    )
    parser.add_argument(
        "--compare",
        choices=RETRIEVERS,
        default=None,
        metavar="RETRIEVER",
        help="also print the paired difference to this retriever (default settings)",
    )
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="also print how many query tokens the gold passages and documents contain",
    )
    parser.add_argument("-v", "--verbose", action="store_true", help="print every question")
    args = parser.parse_args()
    try:
        result = run_eval(
            Path(args.questions),
            args.k,
            index_dir=args.index_dir,
            retriever=args.retriever,
            fusion_depth=args.fusion_depth,
        )
        baseline = args.compare and run_eval(
            Path(args.questions), args.k, index_dir=args.index_dir, retriever=args.compare
        )
    except RagKbError as exc:
        sys.exit(f"error: {exc}")
    if args.verbose:
        k = result["k"]
        for row in result["rows"]:
            print(
                f"Hit@{k}={row['hit']:.0f} R@{k}={row['recall']:.2f} RR={row['rr']:.2f} "
                f"(random {row['random_recall']:.2f}/{row['random_rr']:.2f}) "
                f"[{row['q_lang']}->{row['doc_lang']}{_tags(row)}] "
                f"{row['question']}\n    -> {row['retrieved']}"
            )
        print()
    print(format_report(result))
    if baseline:
        print()
        print(format_comparison(compare(result, baseline)))
    if args.overlap:
        print()
        print(format_overlap(result))


def _label(result: dict) -> str:
    if result["fusion_depth"] is None:
        return result["retriever"]
    return f"{result['retriever']} (fusion depth {result['fusion_depth']})"


def _ci(interval: tuple[float, float], sign: str = "") -> str:
    return f"[{interval[0]:{sign}.2f}, {interval[1]:{sign}.2f}]"


def _tags(row: dict) -> str:
    return "".join(f", {tag}" for tag in ("gloss", "shared_kanji") if row[tag])


def format_report(result: dict) -> str:
    """The summary printed by the CLI (also quoted verbatim in eval/README.md)."""
    k = result["k"]
    lines = [
        f"retriever={_label(result)}, k={k}: {result['n']} questions "
        f"({result['n_cross_lingual']} cross-lingual, "
        f"{result['n_multi_chunk']} with passages in different chunks), "
        f"{result['n_chunks']} chunks from {result['n_documents']} documents",
        f"{'subset':<27}{'n':>4}  {f'Hit@{k} [95% CI]':<18}  {f'MRR@{k} [95% CI]':<18}"
        f"  {f'Recall@{k}':<8}  random Hit / MRR",
    ]
    for name, s in result["summary"].items():
        lines.append(
            f"{name:<27}{s['n']:>4}  "
            f"{s['hit']:.3f} {_ci(s['hit_ci'])}  {s['rr']:.3f} {_ci(s['rr_ci'])}  "
            f"{s['recall']:<8.3f}  {s['random_hit']:.3f} / {s['random_rr']:.3f}"
        )
    lines += ["", f"{'language pair':<27}{'n':>4}  {f'Hit@{k}':>15}  {f'MRR@{k}':>15}"]
    for name, s in result["pairs"].items():
        lines.append(
            f"{name:<27}{s['n']:>4}  "
            f"{s['hit']:.3f} (rnd {s['random_hit']:.3f})  "
            f"{s['rr']:.3f} (rnd {s['random_rr']:.3f})"
        )
    return "\n".join(lines)


def format_overlap(result: dict) -> str:
    """Mean share of query tokens (stopwords removed) in the gold text, per split."""
    lines = [
        "query tokens found in the gold text (BM25 tokens, English stopwords removed)",
        f"{'subset':<27}{'n':>4}  {'gold passages':>13}  {'gold document':>13}"
        f"  {'best other document':>19}",
    ]
    for name, s in result["summary"].items():
        lines.append(
            f"{name:<27}{s['n']:>4}  {s['overlap_passage']:>13.3f}  {s['overlap_document']:>13.3f}"
            f"  {s['overlap_best_other']:>19.3f}"
        )
    return "\n".join(lines)


def format_comparison(comparison: dict) -> str:
    """Paired differences and exact tests printed by ``--compare``."""
    k = comparison["k"]
    lines = [
        f"{comparison['retriever']} minus {comparison['baseline']}, paired over the same questions",
        f"{'subset':<27}{'n':>4}  {f'Hit@{k} diff':<11}{'W/L/T':<9}{'sign p':<8}"
        f"  {f'MRR@{k} diff [95% CI]':<21}  perm. p",
    ]
    for name, s in comparison["splits"].items():
        wlt = f"{s['wins']}/{s['losses']}/{s['ties']}"
        lines.append(
            f"{name:<27}{s['n']:>4}  {s['hit']:<+11.3f}{wlt:<9}{s['hit_p']:<8.3f}"
            f"  {s['rr']:+.3f} {_ci(s['rr_ci'], '+')}  {s['rr_p']:.3f}"
        )
    return "\n".join(lines)


if __name__ == "__main__":
    main()
