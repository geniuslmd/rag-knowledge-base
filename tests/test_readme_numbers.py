"""The evaluation numbers in README.md and eval/README.md must be what run_eval returns.

Rows that need no model weights (hashing; BM25, which only reads the chunk
texts) are checked in the normal suite; dense and hybrid with the default
model, the paired comparisons and the fusion-depth table are integration
tests.
"""

import pytest

from rag_kb import config, ingest
from rag_kb.config import IndexSettings
from rag_kb.evaluate import (
    DEFAULT_QUESTIONS,
    SPLITS,
    compare,
    format_comparison,
    format_overlap,
    format_report,
    run_eval,
)

README = (config.PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
EVAL_README = (config.PROJECT_ROOT / "eval" / "README.md").read_text(encoding="utf-8")
LABELS = {
    ("hf", "dense"): "dense（多言語モデル・既定）",
    ("hashing", "bm25"): "BM25（単語＋CJK 2-gram）",
    ("hf", "hybrid"): "hybrid（上位4件ずつを RRF）",
    ("hashing", "dense"): "hashing（文字 n-gram）",
}
HEADER = (
    "| {} | 全体 {}問 | 同一言語 {}問 | 手がかりなし {}問 | 共通の漢字語 {}問 | グロスあり {}問 |"
)
FUSION_DEPTHS = (4, 10, 20, 44)


@pytest.fixture(scope="module")
def evaluate(tmp_path_factory):
    """run_eval on a freshly built index of the bundled data, cached per setting."""
    built, results = {}, {}

    def run(backend, retriever, fusion_depth=None):
        if backend not in built:
            built[backend] = tmp_path_factory.mktemp(backend) / "index"
            ingest.build_index(
                config.DEFAULT_DATA_DIR, built[backend], IndexSettings(backend=backend)
            )
        key = (backend, retriever, fusion_depth)
        if key not in results:
            results[key] = run_eval(
                DEFAULT_QUESTIONS,
                k=4,
                index_dir=built[backend],
                retriever=retriever,
                fusion_depth=fusion_depth,
            )
        return results[key]

    return run


def _table(metric: str) -> list[str]:
    """The lines of the README table whose header cell is ``metric``."""
    lines = README.splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith(f"| {metric} |"))
    end = next(i for i in range(start, len(lines)) if not lines[i].startswith("|"))
    return lines[start:end]


def _cell(value: float, interval: tuple[float, float]) -> str:
    """A README table cell; a zero-width interval (every question 0) is a footnote."""
    if interval[0] == interval[1]:
        return f"{value:.3f} —†"
    return f"{value:.3f} [{interval[0]:.2f}, {interval[1]:.2f}]"


def _row(label, cells) -> str:
    return f"| {label} | " + " | ".join(cells) + " |"


def _check(evaluate, backend, retriever):
    result = evaluate(backend, retriever)
    s = result["summary"]
    for metric, column in (("Hit@4", "hit"), ("MRR@4", "rr")):
        table = _table(metric)
        assert table[0] == HEADER.format(metric, *(s[name]["n"] for name in SPLITS))
        cells = [_cell(s[name][column], s[name][column + "_ci"]) for name in SPLITS]
        assert _row(LABELS[backend, retriever], cells) in table
        # The random baseline does not depend on the retriever.
        random = [f"{s[name]['random_' + column]:.3f}" for name in SPLITS]
        assert _row("ランダム（期待値）", random) in table
    assert f"{result['n_documents']}文書・{result['n_chunks']}チャンク" in README
    assert f"{result['n']}問（うち {result['n_cross_lingual']}問が" in README
    assert f"Indexed {result['n_chunks']} chunks" in README
    # eval/README.md quotes the full CLI output, language pairs included.
    assert format_report(result) in EVAL_README


def test_readme_hashing_numbers(evaluate):
    _check(evaluate, "hashing", "dense")


def test_readme_bm25_numbers(evaluate):
    _check(evaluate, "hashing", "bm25")


def test_eval_readme_lexical_overlap(evaluate):
    assert format_overlap(evaluate("hashing", "bm25")) in EVAL_README


@pytest.mark.integration
@pytest.mark.parametrize("retriever", ["dense", "hybrid"])
def test_readme_default_model_numbers(evaluate, retriever):
    pytest.importorskip("sentence_transformers")
    _check(evaluate, "hf", retriever)


@pytest.mark.integration
@pytest.mark.parametrize("retriever", ["bm25", "hybrid"])
def test_eval_readme_paired_comparisons_with_dense(evaluate, retriever):
    pytest.importorskip("sentence_transformers")
    comparison = compare(evaluate("hf", retriever), evaluate("hf", "dense"))
    assert format_comparison(comparison) in EVAL_README


@pytest.mark.integration
def test_eval_readme_fusion_depth_table(evaluate):
    pytest.importorskip("sentence_transformers")
    assert FUSION_DEPTHS[-1] == evaluate("hf", "dense")["n_chunks"]  # the whole index
    for depth in FUSION_DEPTHS:
        s = evaluate("hf", "hybrid", depth)["summary"]
        cells = [f"{s[name]['hit']:.3f} / {s[name]['rr']:.3f}" for name in SPLITS]
        assert _row(str(depth), cells) in EVAL_README
