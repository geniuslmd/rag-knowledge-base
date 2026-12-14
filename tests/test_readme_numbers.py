"""The evaluation numbers in README.md and eval/README.md must be what run_eval returns.

Rows that need no model weights (hashing; BM25, which only reads the chunk
texts) are checked in the normal suite; dense and hybrid with the default
model are integration tests.
"""

import re

import pytest

from rag_kb import config, ingest
from rag_kb.config import IndexSettings
from rag_kb.evaluate import DEFAULT_QUESTIONS, SPLITS, format_report, run_eval

README = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
EVAL_README = (config.PROJECT_ROOT / "eval" / "README.md").read_text(encoding="utf-8")
LABELS = {
    ("hf", "dense"): "dense（多言語モデル・既定）",
    ("hashing", "bm25"): "BM25（単語＋CJK 2-gram）",
    ("hf", "hybrid"): "hybrid（RRF, k=60）",
    ("hashing", "dense"): "hashing（文字 n-gram）",
}


@pytest.fixture(scope="module")
def index_dirs(tmp_path_factory):
    built = {}

    def build(backend):
        if backend not in built:
            built[backend] = tmp_path_factory.mktemp(backend) / "index"
            ingest.build_index(
                config.DEFAULT_DATA_DIR, built[backend], IndexSettings(backend=backend)
            )
        return built[backend]

    return build


def _has_row(label, *cells):
    pattern = rf"^\| {re.escape(label)} " + "".join(rf"\| {re.escape(c)} " for c in cells) + r"\|$"
    return re.search(pattern, README, re.MULTILINE) is not None


def _check(index_dirs, backend, retriever):
    result = run_eval(DEFAULT_QUESTIONS, k=4, index_dir=index_dirs(backend), retriever=retriever)
    s = result["summary"]
    cells = [f"{s[name]['recall']:.3f} / {s[name]['rr']:.3f}" for name in SPLITS]
    assert _has_row(LABELS[backend, retriever], *cells)
    # The random baseline and the counts do not depend on the retriever.
    random = [f"{s[name]['random_recall']:.3f} / {s[name]['random_rr']:.3f}" for name in SPLITS]
    assert _has_row("ランダム（期待値）", *random)
    header = (
        "| 検索方式 | 全体 {}問 | 同一言語 {}問 "
        "| クロスリンガル・グロスなし {}問 | グロスあり {}問 |"
    )
    assert header.format(*(s[name]["n"] for name in SPLITS)) in README
    assert f"{result['n_documents']}文書・{result['n_chunks']}チャンク" in README
    assert f"{result['n']}問（うち {result['n_cross_lingual']}問が" in README
    assert f"Indexed {result['n_chunks']} chunks" in README
    # eval/README.md quotes the full CLI output, language pairs included.
    assert format_report(result) in EVAL_README


def test_readme_hashing_numbers(index_dirs):
    _check(index_dirs, "hashing", "dense")


def test_readme_bm25_numbers(index_dirs):
    _check(index_dirs, "hashing", "bm25")


@pytest.mark.integration
@pytest.mark.parametrize("retriever", ["dense", "hybrid"])
def test_readme_default_model_numbers(index_dirs, retriever):
    pytest.importorskip("sentence_transformers")
    _check(index_dirs, "hf", retriever)
