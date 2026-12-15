import json
from itertools import permutations

import pytest

from rag_kb import ingest
from rag_kb.evaluate import (
    SPLITS,
    detect_language,
    is_glossed,
    random_recall,
    random_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    run_eval,
    shares_han_word,
)


def test_recall_counts_passages_not_chunks():
    # Two passages; the first is in chunk a or b (overlap), the second in c.
    passages = [{"a", "b"}, {"c"}]
    assert recall_at_k(["b", "x"], passages) == 0.5
    assert recall_at_k(["a", "b"], passages) == 0.5
    assert recall_at_k(["c", "a"], passages) == 1.0
    assert recall_at_k(["x", "y"], passages) == 0.0
    assert recall_at_k(["a"], []) == 0.0


def test_reciprocal_rank_positions():
    assert reciprocal_rank(["a", "b"], {"a"}) == 1.0
    assert reciprocal_rank(["x", "a"], {"a"}) == 0.5
    assert reciprocal_rank(["x", "y"], {"a"}) == 0.0
    assert reciprocal_rank(["a"], set()) == 0.0


@pytest.mark.parametrize("relevant", [[{"c0"}], [{"c0", "c1"}], [{"c0"}, {"c2", "c3", "c4"}]])
def test_random_baselines_match_brute_force(relevant):
    n, k = 7, 3
    chunks = [f"c{i}" for i in range(n)]
    rankings = list(permutations(chunks, k))  # every equally likely top-k list
    union = set().union(*relevant)
    exact_recall = sum(recall_at_k(list(r), relevant) for r in rankings) / len(rankings)
    exact_rr = sum(reciprocal_rank(list(r), union) for r in rankings) / len(rankings)
    assert random_recall(n, k, relevant) == pytest.approx(exact_recall)
    assert random_reciprocal_rank(n, k, len(union)) == pytest.approx(exact_rr)


@pytest.mark.parametrize(
    ("text", "lang"),
    [
        ("What is hatsumode?", "en"),
        ("LangGraph 中的检查点（checkpointer）有什么作用？", "zh"),
        ("日本人冬天为什么喜欢去泡温泉？", "zh"),
        ("LangGraphのステートグラフとは何ですか？", "ja"),
        ("一汁三菜とはどのような献立ですか？", "ja"),
    ],
)
def test_detect_language(text, lang):
    assert detect_language(text) == lang


def _questions(tmp_path, items):
    path = tmp_path / "questions.json"
    path.write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return path


def test_run_eval_reports_random_baseline_and_cross_lingual_count(
    hashing_backend, tiny_corpus, tmp_path
):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(tmp_path, [
        {"question": "passengers between cities", "source": "trains.md",
         "passages": ["efficient way to move many passengers"]},
        {"question": "猫はどのくらい眠りますか？", "source": "cats.md",
         "passages": ["sleeping many hours a day"]},
    ])
    result = run_eval(questions, k=1, index_dir=tmp_path / "index")
    assert result["n_chunks"] == 2 and result["n_cross_lingual"] == 1
    first = result["rows"][0]
    assert first["retrieved"] == ["trains.md#1"] and first["recall"] == 1.0
    assert first["random_recall"] == pytest.approx(0.5)
    assert result["summary"]["cross-lingual clean"]["n"] == 1
    assert result["pairs"]["ja->en"]["n"] == 1


def test_glossed_cross_lingual_questions_are_scored_separately(
    hashing_backend, tiny_corpus, tmp_path
):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(tmp_path, [
        {"question": "猫（cats）はよく眠りますか？", "source": "cats.md",
         "passages": ["sleeping many hours a day"], "gloss": True},
        {"question": "猫はよく眠りますか？", "source": "cats.md",
         "passages": ["sleeping many hours a day"]},
        {"question": "Do cats sleep a lot?", "source": "cats.md",
         "passages": ["sleeping many hours a day"]},
    ])
    summary = run_eval(questions, k=1, index_dir=tmp_path / "index")["summary"]
    assert [summary[s]["n"] for s in SPLITS] == [3, 1, 1, 0, 1]


def test_same_language_question_tagged_as_glossed_is_an_error(
    hashing_backend, tiny_corpus, tmp_path
):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(tmp_path, [
        {"question": "Do cats sleep?", "source": "cats.md",
         "passages": ["sleeping many hours a day"], "gloss": True},
    ])
    with pytest.raises(ValueError, match="tagged as gloss"):
        run_eval(questions, k=1, index_dir=tmp_path / "index")


@pytest.mark.parametrize(
    ("question", "document", "glossed"),
    [
        ("LangGraph 中的检查点（checkpointer）有什么作用？", "A checkpointer saves state.", True),
        ("检查点有什么作用？", "A checkpointer saves state.", False),
        ("How does BM25 work?", "BM25 はこれを改良したもので", True),
        ("What is Obon?", "お盆の時期には帰省する人が多く", False),
        ("日本人冬天为什么喜欢去泡温泉？", "温泉で体を温める人も多い季節です。", False),
        ("Do cats sleep?", "Cats sleep.", False),
    ],
)
def test_is_glossed(question, document, glossed):
    assert is_glossed(question, document) is glossed


@pytest.mark.parametrize(
    ("question", "document", "shared"),
    [
        ("日本的梅雨大约在什么时候？", "6月頃には梅雨があります。", True),
        ("冬至の日に何を食べますか？", "冬至这一天，北方人吃饺子。", True),
        # One shared character (冬) is not a shared word.
        ("冬天喜欢做什么？", "冬はスキーが人気です。", False),
        # Same spelling only after NFKC (CJK compatibility ideograph U+F9F4 for 林).
        ("\uf9f4木的季节", "林木の季節です。", True),
        # Only Chinese <-> Japanese pairs count.
        ("梅雨是什么？", "梅雨是一个季节。", False),
        ("What is tsuyu?", "梅雨があります。", False),
    ],
)
def test_shares_han_word(question, document, shared):
    assert shares_han_word(question, document) is shared


def test_run_eval_rejects_a_passage_no_chunk_contains(hashing_backend, tiny_corpus, tmp_path):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(tmp_path, [
        {"question": "cats", "source": "cats.md", "passages": ["not in the text"]},
    ])
    with pytest.raises(ValueError, match="No chunk of cats.md contains"):
        run_eval(questions, k=1, index_dir=tmp_path / "index")
