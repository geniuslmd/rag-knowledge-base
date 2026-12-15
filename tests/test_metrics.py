import json
from itertools import permutations, product

import pytest

from rag_kb import ingest
from rag_kb.errors import EvalDataError
from rag_kb.evaluate import (
    SPLITS,
    bootstrap_ci,
    clopper_pearson,
    compare,
    detect_language,
    is_glossed,
    lexical_overlap,
    paired_permutation_test,
    random_hit,
    random_recall,
    random_reciprocal_rank,
    recall_at_k,
    reciprocal_rank,
    run_eval,
    shares_han_word,
    sign_test,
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
    exact_hit = sum(bool(union & set(r)) for r in rankings) / len(rankings)
    assert random_recall(n, k, relevant) == pytest.approx(exact_recall)
    assert random_hit(n, k, len(union)) == pytest.approx(exact_hit)
    assert random_reciprocal_rank(n, k, len(union)) == pytest.approx(exact_rr)


def test_bootstrap_ci_brackets_the_mean_and_is_reproducible():
    values = [0.0] * 10 + [1.0] * 10
    low, high = bootstrap_ci(values)
    # Normal approximation for a proportion of 0.5 with n=20: 0.5 +- 0.22.
    assert 0.24 < low < 0.33 and 0.67 < high < 0.76
    assert bootstrap_ci(values) == (low, high)
    assert bootstrap_ci([0.25] * 7) == (0.25, 0.25)
    assert bootstrap_ci([]) == (0.0, 0.0)


def test_clopper_pearson_matches_closed_forms():
    # 0 of n: the upper bound solves (1 - p)^n = 0.025; n of n mirrors it.
    assert clopper_pearson(0, 10) == pytest.approx((0.0, 1 - 0.025 ** (1 / 10)))
    assert clopper_pearson(27, 27) == pytest.approx((0.025 ** (1 / 27), 1.0))
    # 5 of 10, from beta quantiles (scipy.stats.beta.ppf(0.025, 5, 6)).
    assert clopper_pearson(5, 10) == pytest.approx((0.187086, 0.812914), abs=1e-6)


def test_lexical_overlap_counts_content_query_tokens_in_the_text():
    # "what", "is", "the" are stopwords; of "cat", "s" and "nap", only "cat" is in the text.
    assert lexical_overlap("What is the cat's nap?", "A cat sleeps.") == pytest.approx(1 / 3)
    assert lexical_overlap("温泉はどこ", "温泉に入る") == pytest.approx(1 / 4)
    assert lexical_overlap("What is it?", "anything") == 0.0


def test_sign_test_is_the_exact_binomial_tail():
    assert sign_test(0, 4) == pytest.approx(2 / 16)  # 4 losses, 0 wins: p = 0.125
    assert sign_test(1, 0) == 1.0
    assert sign_test(0, 0) == 1.0
    assert sign_test(2, 8) == pytest.approx(2 * (1 + 10 + 45) / 1024)


@pytest.mark.parametrize("diffs", [[0.5, 0.25, -1 / 3, 0.0, 1.0], [-0.75, -0.5, -0.25], [0.0, 0.0]])
def test_permutation_test_matches_brute_force_sign_flips(diffs):
    observed = abs(sum(diffs))
    nonzero = [d for d in diffs if d]
    flips = list(product([1, -1], repeat=len(nonzero)))
    sums = [abs(sum(s * d for s, d in zip(f, nonzero, strict=True))) for f in flips]
    extreme = sum(total >= observed - 1e-9 for total in sums)
    assert paired_permutation_test(diffs, k=4) == pytest.approx(extreme / len(flips))


def _row(question, split, hit, rr):
    return {"question": question, "split": split, "hit": hit, "recall": hit, "rr": rr}


def test_compare_gives_paired_differences_and_tests_per_split():
    base = {
        "retriever": "dense",
        "fusion_depth": None,
        "k": 4,
        "rows": [
            _row("a", "same-language", 1.0, 1.0),
            _row("b", "cross-lingual clean", 1.0, 0.5),
            _row("c", "cross-lingual clean", 0.0, 0.0),
        ],
    }
    other = {
        "retriever": "bm25",
        "fusion_depth": None,
        "k": 4,
        "rows": [
            _row("b", "cross-lingual clean", 0.0, 0.0),
            _row("a", "same-language", 1.0, 1.0),
            _row("c", "cross-lingual clean", 0.0, 0.0),
        ],
    }
    table = compare(other, base)["splits"]
    clean = table["cross-lingual clean"]
    assert (clean["wins"], clean["losses"], clean["ties"]) == (0, 1, 1)
    assert clean["hit"] == -0.5 and clean["hit_p"] == 1.0
    assert clean["rr"] == -0.25 and clean["rr_p"] == 1.0
    assert table["same-language"]["rr"] == 0.0
    with pytest.raises(EvalDataError, match="same questions"):
        compare(other, {**base, "rows": base["rows"][:1]})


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
    questions = _questions(
        tmp_path,
        [
            {
                "question": "passengers between cities",
                "source": "trains.md",
                "passages": ["efficient way to move many passengers"],
            },
            {
                "question": "猫はどのくらい眠りますか？",
                "source": "cats.md",
                "passages": ["sleeping many hours a day"],
            },
        ],
    )
    result = run_eval(questions, k=1, index_dir=tmp_path / "index")
    assert result["n_chunks"] == 2 and result["n_cross_lingual"] == 1
    first = result["rows"][0]
    assert first["retrieved"] == ["trains.md#1"] and first["recall"] == 1.0
    assert first["random_recall"] == pytest.approx(0.5)
    assert result["summary"]["cross-lingual clean"]["n"] == 1
    assert result["summary"]["all"]["hit_ci"][0] <= result["summary"]["all"]["hit"]
    assert result["pairs"]["ja->en"]["n"] == 1


def test_glossed_cross_lingual_questions_are_scored_separately(
    hashing_backend, tiny_corpus, tmp_path
):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(
        tmp_path,
        [
            {
                "question": "猫（cats）はよく眠りますか？",
                "source": "cats.md",
                "passages": ["sleeping many hours a day"],
                "gloss": True,
            },
            {
                "question": "猫はよく眠りますか？",
                "source": "cats.md",
                "passages": ["sleeping many hours a day"],
            },
            {
                "question": "Do cats sleep a lot?",
                "source": "cats.md",
                "passages": ["sleeping many hours a day"],
            },
        ],
    )
    summary = run_eval(questions, k=1, index_dir=tmp_path / "index")["summary"]
    assert [summary[s]["n"] for s in SPLITS] == [3, 1, 1, 0, 1]


def test_same_language_question_tagged_as_glossed_is_an_error(
    hashing_backend, tiny_corpus, tmp_path
):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    questions = _questions(
        tmp_path,
        [
            {
                "question": "Do cats sleep?",
                "source": "cats.md",
                "passages": ["sleeping many hours a day"],
                "gloss": True,
            },
        ],
    )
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
    questions = _questions(
        tmp_path,
        [
            {"question": "cats", "source": "cats.md", "passages": ["not in the text"]},
        ],
    )
    with pytest.raises(ValueError, match="No chunk of cats.md contains"):
        run_eval(questions, k=1, index_dir=tmp_path / "index")
