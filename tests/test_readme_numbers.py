"""The evaluation numbers quoted in README.md must be what run_eval returns.

The hashing backend is deterministic and needs no model weights, so its
check runs in the normal suite; the default model's check is integration.
"""

import re

import pytest

from rag_kb import config, ingest
from rag_kb.config import IndexSettings
from rag_kb.evaluate import DEFAULT_QUESTIONS, run_eval

README = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
LABELS = {"hf": "多言語モデル（既定）", "hashing": "hashing（文字 n-gram）"}


def _eval(backend, tmp_path):
    ingest.build_index(config.DEFAULT_DATA_DIR, tmp_path / "index", IndexSettings(backend=backend))
    return run_eval(DEFAULT_QUESTIONS, k=4, index_dir=tmp_path / "index")


def _has_row(label, *cells):
    pattern = rf"^\| {re.escape(label)} " + "".join(rf"\| {re.escape(c)} " for c in cells) + r"\|$"
    return re.search(pattern, README, re.MULTILINE) is not None


def _pair(s, a, b):
    return f"{s[a]:.3f} / {s[b]:.3f}"


def _check(result, label):
    s = result["summary"]
    full, same, cross = s["all"], s["same-language"], s["cross-lingual"]
    assert _has_row(label, f"{full['recall']:.3f}", f"{full['rr']:.3f}")
    assert _has_row(label, _pair(same, "recall", "rr"), _pair(cross, "recall", "rr"))
    assert f"Recall@4 = {full['recall']:.3f}, MRR@4 = {full['rr']:.3f}" in README
    # Random baselines and counts are the same for both backends.
    random_row = (f"{full['random_recall']:.3f}", f"{full['random_rr']:.3f}")
    assert _has_row("ランダム（期待値）", *random_row)
    assert _has_row(
        "ランダム（期待値）",
        _pair(same, "random_recall", "random_rr"),
        _pair(cross, "random_recall", "random_rr"),
    )
    assert f"{result['n']}問" in README and f"{result['n_cross_lingual']}問が" in README
    assert f"{result['n_documents']}文書" in README and f"{result['n_chunks']}チャンク" in README
    assert f"同一言語 {same['n']}問" in README and f"クロスリンガル {cross['n']}問" in README


def test_readme_hashing_numbers(tmp_path):
    _check(_eval("hashing", tmp_path), LABELS["hashing"])


@pytest.mark.integration
def test_readme_default_model_numbers(tmp_path):
    pytest.importorskip("sentence_transformers")
    _check(_eval("hf", tmp_path), LABELS["hf"])
