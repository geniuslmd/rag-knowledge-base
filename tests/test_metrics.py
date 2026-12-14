import json
from itertools import permutations

import pytest

from rag_kb import ingest
from rag_kb.evaluate import (
    detect_language,
    random_recall,
    random_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    run_eval,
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
    assert result["summary"]["cross-lingual"]["n"] == 1


def test_run_eval_rejects_a_passage_no_chunk_contains(hashing_backend, tiny_corpus, tmp_path):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(tmp_path, [
        {"question": "cats", "source": "cats.md", "passages": ["not in the text"]},
    ])
    with pytest.raises(ValueError, match="No chunk of cats.md contains"):
        run_eval(questions, k=1, index_dir=tmp_path / "index")
