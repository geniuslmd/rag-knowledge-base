import math

import pytest
from langchain_core.documents import Document

from rag_kb import ingest
from rag_kb.bm25 import BM25, reciprocal_rank_fusion, tokenize
from rag_kb.errors import ConfigError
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


def test_words_keep_non_ascii_letters():
    assert tokenize("Café au lait, naïve façade") == ["café", "au", "lait", "naïve", "façade"]
    assert tokenize("create_agent v1.2") == ["create", "agent", "v1", "2"]


def test_hangul_is_indexed_like_other_cjk_scripts():
    assert tokenize("한국어 검색", query=True) == ["한국", "국어", "검색"]


def test_nakaguro_separates_words_and_the_long_vowel_mark_is_no_token():
    assert tokenize("ベクトル・データ", query=True) == ["ベク", "クト", "トル", "デー", "ータ"]
    assert tokenize("データ") == ["デ", "タ", "デー", "ータ"]
    assert tokenize("・ー", query=True) == []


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


def test_english_stopwords_are_not_searched_for():
    bm = BM25(["a", "b", "c"], ["The cat sat.", "What a dog.", "Fish swim in the sea."])
    assert bm.search("What is the", 5) == []
    assert bm.search("What is the cat?", 5) == ["a"]


def test_terms_in_more_than_half_of_the_chunks_are_not_searched_for():
    filler = [f"filler{i}" for i in range(7)]
    ids = [f"c{i}" for i in range(10)]
    texts = ["cats purr", "cats nap", "dogs bark", *filler]
    assert BM25(ids, texts).search("cats", 5) == ["c0", "c1"]  # 2 of 10 chunks
    common = ["cats " + t for t in texts[:6]] + texts[6:]
    assert BM25(ids, common).search("cats", 5) == []  # 6 of 10 chunks


@pytest.mark.parametrize(
    ("ids", "texts"), [(["a"], ["cats purr"]), (["a", "b"], ["cats purr", "cats nap"])]
)
def test_a_tiny_index_still_searches_terms_found_in_most_chunks(ids, texts):
    # Below 10 chunks the document-frequency rule does not apply.
    assert BM25(ids, texts).search("cats", 5) == ids


def test_bm25_search_returns_only_matches_with_ties_by_id():
    bm = BM25(["b", "a", "c", "d", "e"], ["same words", "same words", "other", "x", "y"])
    assert bm.search("words", 5) == ["a", "b"]
    assert bm.search("absent", 5) == []


@pytest.mark.parametrize(("ids", "texts"), [([], []), (["a"], [""]), (["a", "b"], ["。", "!?"])])
def test_bm25_on_a_corpus_without_tokens_matches_nothing(ids, texts):
    bm = BM25(ids, texts)
    assert bm.score("cat") == [0.0] * len(ids)
    assert bm.search("cat 秋", 5) == []


def test_reciprocal_rank_fusion():
    fused = reciprocal_rank_fusion([["x", "y", "z"], ["y", "w"]], k=3)
    # y: 1/62 + 1/61 beats x: 1/61; z (1/63) and w (1/62): w first.
    assert fused == ["y", "x", "w"]


def test_fusion_ties_go_to_the_better_rank_in_the_first_list():
    # Disjoint lists tie in pairs (1/61, 1/61, 1/62, 1/62). The first list
    # (dense, in hybrid search) wins each tie, not the alphabetically first id.
    assert reciprocal_rank_fusion([["z", "y"], ["a", "b"]], k=4) == ["z", "a", "y", "b"]
    # Items only in later lists keep their order there.
    assert reciprocal_rank_fusion([["m"], ["z", "a"], ["b", "y"]], k=5) == ["m", "z", "b", "a", "y"]


@pytest.mark.parametrize("retriever", ["dense", "bm25", "hybrid"])
def test_every_retriever_finds_the_obvious_chunk(tiny_corpus, tmp_path, retriever):
    ingest.build_index(tiny_corpus, tmp_path / "index", HASHING)
    with load_index(tmp_path / "index") as index:
        hits = index.search("passengers between cities", 1, retriever)
    assert [h.id for h in hits] == ["trains.md#1"]


def _fake_rankings(index, dense_order, lexical_order):
    """Make the index's dense and BM25 searches return fixed rankings."""
    docs = {i: Document(id=i, page_content=i) for i in dense_order}
    index.dense = lambda query, k: [docs[i] for i in dense_order[:k]]
    index.bm25 = lambda query, k: [docs[i] for i in lexical_order[:k]]


def test_hybrid_fuses_the_two_top_k_lists(tiny_corpus, tmp_path):
    ingest.build_index(tiny_corpus, tmp_path / "index", HASHING)
    with load_index(tmp_path / "index") as index:
        # BM25 matches only three chunks. Fusing them with the full dense
        # ranking put c first (1/63 + 1/63 beats a's 1/61), although c is in
        # neither retriever's top 2.
        _fake_rankings(index, ["a", "b", "c", "d", "e", "f"], ["f", "e", "c"])
        assert [d.id for d in index.hybrid("q", 2)] == ["a", "f"]


def test_fusion_depth_must_cover_k_and_needs_hybrid(tiny_corpus, tmp_path):
    ingest.build_index(tiny_corpus, tmp_path / "index", HASHING)
    with load_index(tmp_path / "index") as index:
        _fake_rankings(index, ["a", "b", "c", "d", "e", "f"], ["f", "e", "c"])
        assert [d.id for d in index.search("q", 2, "hybrid", fusion_depth=6)] == ["c", "f"]
        with pytest.raises(ConfigError, match="at least k"):
            index.hybrid("q", 2, depth=1)
        with pytest.raises(ConfigError, match="only applies to the hybrid"):
            index.search("q", 1, "dense", fusion_depth=4)
