"""Okapi BM25 over the indexed chunks, with a CJK-aware tokenizer, and
reciprocal rank fusion (RRF) for hybrid retrieval.

A small own implementation rather than a dependency: the whole scorer is
a few dozen lines, it needs no fitted state beyond the chunk texts already
stored in the index, and it breaks ties by chunk id like the dense search.

Tokens: NFKC-normalised, lower-cased words of letters and digits in any
script that separates words with spaces (café, naïve), plus overlapping
character bigrams for runs of kana, Han and Hangul (bigrams are the usual
dictionary-free way to index text without spaces, and Korean words are
long enough that bigrams also match their inflected forms). The katakana
middle dot ・ separates words; the long-vowel mark ー belongs to the word
it lengthens and is never a token on its own. Documents also
index every CJK character on its own, so that a one-character query run
such as 「秋」 can match "秋に" in a document. Queries use bigrams, and a
unigram only for a one-character run: a bigram already requires both of
its characters, and querying the unigrams of longer runs as well would
mostly add matches on single characters that Chinese and Japanese text
share without sharing a word (日, 本, 人).
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict

_WORD = re.compile(r"[^\W_]+")
# Kana (without the middle dot U+30FB), Han, Hangul syllables and jamo.
_CJK_RUN = re.compile(
    "[\u3040-\u30fa\u30fc-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff"
    "\u1100-\u11ff\u3130-\u318f\uac00-\ud7af]+"
)
_LONG_VOWEL = "\u30fc"  # ー

MIN_CHUNKS_FOR_DF_RULE = 10
RRF_K = 60  # the constant from the original RRF paper (Cormack et al., 2009)


def tokenize(text: str, *, query: bool = False) -> list[str]:
    """Index tokens of a document, or with ``query=True`` the tokens to search for."""
    text = unicodedata.normalize("NFKC", text).lower()
    tokens = _WORD.findall(_CJK_RUN.sub(" ", text))
    for run in _CJK_RUN.findall(text):
        bigrams = [run[i : i + 2] for i in range(len(run) - 1)]
        unigrams = [char for char in run if char != _LONG_VOWEL]
        tokens.extend(bigrams if query and bigrams else unigrams + bigrams)
    return tokens


class BM25:
    def __init__(self, ids: list[str], texts: list[str], k1: float = 1.2, b: float = 0.75):
        self.ids = ids
        self.k1, self.b = k1, b
        self.docs = [Counter(tokenize(t)) for t in texts]
        self.lengths = [sum(d.values()) for d in self.docs]
        # With no tokens in any document nothing can match; 1.0 avoids 0 / 0.
        self.avg_length = sum(self.lengths) / len(self.lengths) if any(self.lengths) else 1.0
        df = Counter(term for doc in self.docs for term in doc)
        n = len(self.docs)
        # Non-negative IDF variant (as in Lucene).
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}
        # Terms that are not searched for (docs/design.md): English stopwords,
        # and, in an index of at least MIN_CHUNKS_FOR_DF_RULE chunks, terms in
        # more than half of them, where the classic Robertson-Sparck Jones IDF
        # is not positive. In a smaller index "half the chunks" is one or two
        # chunks, and the rule would drop real terms (all of them, with a single
        # chunk). The rule was fixed before the evaluation was re-run, but after
        # the function-word mechanism had been seen on this eval set, so it is
        # not a blind choice.
        from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

        common = {t for t, f in df.items() if f > n / 2} if n >= MIN_CHUNKS_FOR_DF_RULE else set()
        self.ignored = ENGLISH_STOP_WORDS | common

    def query_terms(self, query: str) -> set[str]:
        """The query's tokens that are indexed and carry weight."""
        return set(tokenize(query, query=True)) & self.idf.keys() - self.ignored

    def score(self, query: str) -> list[float]:
        terms = self.query_terms(query)
        scores = []
        for doc, length in zip(self.docs, self.lengths, strict=True):
            norm = self.k1 * (1 - self.b + self.b * length / self.avg_length)
            scores.append(
                sum(
                    self.idf[t] * doc[t] * (self.k1 + 1) / (doc[t] + norm)
                    for t in terms
                    if t in doc
                )
            )
        return scores

    def search(self, query: str, k: int) -> list[str]:
        """Ids of the top-k chunks with a positive score, best first, ties by id."""
        ranked = sorted(
            ((s, i) for s, i in zip(self.score(query), self.ids, strict=True) if s > 0),
            key=lambda h: (-round(h[0], 9), h[1]),
        )
        return [i for _, i in ranked[:k]]


def reciprocal_rank_fusion(rankings: list[list[str]], k: int, c: int = RRF_K) -> list[str]:
    """Fuse ranked id lists: score(id) = sum over lists of 1 / (c + rank).

    Equal scores are common (two disjoint lists tie in pairs: 1/61 and 1/61,
    1/62 and 1/62, ...). They are broken by the rank in the first list, then
    in the next, so the first list (dense, in hybrid search) wins each tie;
    the id only separates items that are tied everywhere.
    """
    scores: dict[str, float] = defaultdict(float)
    ranks: dict[str, list[float]] = defaultdict(lambda: [math.inf] * len(rankings))
    for position, ranking in enumerate(rankings):
        for rank, item in enumerate(ranking, start=1):
            scores[item] += 1.0 / (c + rank)
            ranks[item][position] = rank
    return sorted(scores, key=lambda i: (-round(scores[i], 12), ranks[i], i))[:k]
