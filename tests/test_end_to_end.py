"""End-to-end tests of the real ingest -> load -> ask / evaluate functions.

They use the hashing backend (no model weights), so they are fast and run
offline once the tokenizer is cached.
"""

import pytest

from rag_kb import config, ingest
from rag_kb.evaluate import DEFAULT_QUESTIONS, run_eval
from rag_kb.query import ask
from rag_kb.store import load_store, read_marker


def test_ingest_then_ask_extractive(hashing_backend, tiny_corpus, tmp_path):
    index_dir = tmp_path / "index"
    assert ingest.build_index(tiny_corpus, index_dir) == 2
    assert read_marker(index_dir)["backend"] == "hashing"
    assert load_store(index_dir)._collection.count() == 2
    out = ask("passengers between cities", k=1, index_dir=index_dir)
    assert "[1] trains.md (chunk 1)" in out
    assert "Trains run on rails" in out
    assert "cats.md" not in out


def test_query_uses_the_backend_recorded_in_the_index(tiny_corpus, tmp_path, monkeypatch):
    ingest.build_index(tiny_corpus, tmp_path / "index", backend="hashing")
    # A different backend in the environment must not be used for queries.
    monkeypatch.setattr(config, "EMBEDDING_BACKEND", "no-such-backend")
    out = ask("passengers between cities", k=1, index_dir=tmp_path / "index")
    assert "trains.md" in out


def test_ask_on_missing_index_explains_what_to_do(tmp_path):
    with pytest.raises(SystemExit, match="Run `python -m rag_kb.ingest` first"):
        ask("anything", index_dir=tmp_path / "nothing-here")


@pytest.fixture(scope="module")
def bundled_hashing_eval(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("bundled") / "index"
    ingest.build_index(config.DEFAULT_DATA_DIR, index_dir, backend="hashing")
    return run_eval(DEFAULT_QUESTIONS, k=4, index_dir=index_dir)


def test_bundled_eval_runs_on_every_question(bundled_hashing_eval):
    result = bundled_hashing_eval
    # run_eval raises if any expected passage is missing from every chunk.
    assert result["n"] == len(result["rows"]) == 42
    assert result["n_documents"] == 9
    assert {r["q_lang"] for r in result["rows"]} == {"en", "zh", "ja"}
    assert {r["doc_lang"] for r in result["rows"]} == {"en", "zh", "ja"}


def test_bundled_eval_separates_retrieval_from_random(bundled_hashing_eval):
    summary = bundled_hashing_eval["summary"]["all"]
    assert summary["random_recall"] < 0.15
    assert summary["recall"] > 3 * summary["random_recall"]
    assert summary["rr"] > 3 * summary["random_rr"]
