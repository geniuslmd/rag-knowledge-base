import math

import pytest

from rag_kb import ingest
from rag_kb.bm25 import BM25, reciprocal_rank_fusion, tokenize
from rag_kb.store import load_index

from .conftest import HASHING


def test_query_tokens_are_words_and_cjk_bigrams():
    assert tokenize("LangGraph の検査点", query=True) == ["langgraph", "の検", "検査", "査点"]
    assert tokenize("温泉", query=True) == ["温泉"]
    # A one-character run has no bigram; it is searched as a unigram.
    assert tokenize("春", query=True) == ["春"]


def test_documents_also_index_every_cjk_character():
    assert tokenize("BM25 の検査") == ["bm25", "の", "検", "査", "の検", "検査"]
    assert tokenize("春") == ["春"]


def test_tokenize_normalises_width_and_case():
    assert tokenize("ＢＭ２５ ｶﾀｶﾅ", query=True) == ["bm25", "カタ", "タカ", "カナ"]


def test_one_character_cjk_query_matches_inside_longer_runs():
    bm = BM25(["autumn", "spring"], ["秋になると紅葉が美しい。", "春は桜の季節です。"])
    assert bm.search("秋", 5) == ["autumn"]
    assert bm.search("秋は？", 5) == []  # bigrams only: 秋は is in neither


def test_bm25_matches_the_formula():
    bm = BM25(["a", "b", "c"], ["cat cat dog", "dog", "fish"])
    idf_cat = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    avg = (3 + 1 + 1) / 3
    norm = 1.2 * (1 - 0.75 + 0.75 * 3 / avg)
    assert bm.score("cat")[0] == pytest.approx(idf_cat * 2 * 2.2 / (2 + norm))
    assert bm.score("cat")[1:] == [0.0, 0.0]


def test_bm25_search_returns_only_matches_with_ties_by_id():
    bm = BM25(["b", "a", "c"], ["same words", "same words", "other"])
    assert bm.search("words", 5) == ["a", "b"]
    assert bm.search("absent", 5) == []


@pytest.mark.parametrize(
    ("ids", "texts"), [([], []), (["a"], [""]), (["a", "b"], ["。", "!?"])]
)
def test_bm25_on_a_corpus_without_tokens_matches_nothing(ids, texts):
    bm = BM25(ids, texts)
    assert bm.score("cat") == [0.0] * len(ids)
    assert bm.search("cat 秋", 5) == []


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "w"]], k=3)
    # y: 1/62 + 1/61 beats x: 1/61; z (1/63) and w (1/62): w first.
    assert fused == ["y", "x", "w"]


@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid"])
def test_every_retriever_finds_the_obvious_chunk(tiny_corpus, tmp_path, retriever):
    ingest.build_index(tiny_corpus, tmp_path / "index", HASHING)
    with load_index(tmp_path / "index") as index:
        hits = index.search("passengers between cities", 1, retriever)
    assert [h.id for h in hits] == ["trains.md#1"]
