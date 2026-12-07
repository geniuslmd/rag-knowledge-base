from rag_kb.evaluate import recall_at_k, reciprocal_rank


def test_recall_at_k_full_hit():
    assert recall_at_k(["a.md", "b.md"], ["a.md"]) == 1.0


def test_recall_at_k_partial():
    assert recall_at_k(["a.md", "x.md"], ["a.md", "b.md"]) == 0.5


def test_recall_at_k_miss():
    assert recall_at_k(["x.md", "y.md"], ["a.md"]) == 0.0


def test_reciprocal_rank_positions():
    assert reciprocal_rank(["a.md", "b.md"], ["a.md"]) == 1.0
    assert reciprocal_rank(["x.md", "a.md"], ["a.md"]) == 0.5
    assert reciprocal_rank(["x.md", "y.md"], ["a.md"]) == 0.0


def test_empty_expected_is_zero():
    assert recall_at_k(["a.md"], []) == 0.0
    assert reciprocal_rank(["a.md"], []) == 0.0
