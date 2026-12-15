"""End-to-end tests of the real ingest -> load -> ask / evaluate functions.

They use the hashing backend (no model weights), so they are fast and run
offline once the tokenizer is cached.
"""

import json

import pytest

from rag_kb import config, ingest
from rag_kb.bm25 import tokenize
from rag_kb.errors import ConfigError, IndexNotFoundError
from rag_kb.evaluate import DEFAULT_QUESTIONS, is_glossed, run_eval, shares_han_word
from rag_kb.query import ask
from rag_kb.store import read_marker

from .conftest import HASHING, count


def test_ingest_then_ask_extractive(hashing_backend, tiny_corpus, tmp_path):
    index_dir = tmp_path / "index"
    assert ingest.build_index(tiny_corpus, index_dir) == 2
    assert read_marker(index_dir)["settings"]["backend"] == "hashing"
    assert count(index_dir) == 2
    out = ask("passengers between cities", k=1, index_dir=index_dir)
    assert "[1] trains.md (chunk 1)" in out
    assert "Trains run on rails" in out
    assert "cats.md" not in out


def test_query_uses_the_backend_recorded_in_the_index(tiny_corpus, tmp_path, monkeypatch):
    ingest.build_index(tiny_corpus, tmp_path / "index", HASHING)
    # A different backend in the environment must not be used for queries.
    monkeypatch.setenv("RAG_KB_EMBEDDING", "no-such-backend")
    out = ask("passengers between cities", k=1, index_dir=tmp_path / "index")
    assert "trains.md" in out


def test_ask_on_missing_index_explains_what_to_do(tmp_path):
    with pytest.raises(IndexNotFoundError, match="Run `python -m rag_kb.ingest` first"):
        ask("anything", index_dir=tmp_path / "nothing-here")


@pytest.mark.parametrize("k", [0, -1])
def test_k_below_one_is_rejected_not_replaced_by_the_default(
    hashing_backend, tiny_corpus, tmp_path, k
):
    ingest.build_index(tiny_corpus, tmp_path / "index")
    with pytest.raises(ConfigError, match="positive integer"):
        ask("cats", k=k, index_dir=tmp_path / "index")
    with pytest.raises(ConfigError, match="positive integer"):
        run_eval(DEFAULT_QUESTIONS, k=k, index_dir=tmp_path / "index")


@pytest.fixture(scope="module")
def bundled_hashing_eval(tmp_path_factory):
    index_dir = tmp_path_factory.mktemp("bundled") / "index"
    ingest.build_index(config.DEFAULT_DATA_DIR, index_dir, HASHING)
    return run_eval(DEFAULT_QUESTIONS, k=4, index_dir=index_dir)


def test_bundled_eval_runs_on_every_question(bundled_hashing_eval):
    result = bundled_hashing_eval
    # run_eval raises if any expected passage is missing from every chunk.
    assert result["n"] == len(result["rows"]) == 53
    assert result["n_documents"] == 9
    assert result["n_multi_chunk"] >= 3
    assert {r["q_lang"] for r in result["rows"]} == {"en", "zh", "ja"}
    assert {r["doc_lang"] for r in result["rows"]} == {"en", "zh", "ja"}


def test_bundled_eval_covers_every_split_and_language_pair(bundled_hashing_eval):
    summary = bundled_hashing_eval["summary"]
    assert summary["cross-lingual clean"]["n"] >= 8
    assert summary["cross-lingual shared-kanji"]["n"] >= 4
    assert summary["cross-lingual glossed"]["n"] >= 8
    assert sum(summary[s]["n"] for s in summary if s != "all") == summary["all"]["n"]
    pairs = bundled_hashing_eval["pairs"]
    assert len(pairs) == 9 and all(p["n"] >= 3 for p in pairs.values())


def _bundled_items_and_docs():
    items = json.loads(DEFAULT_QUESTIONS.read_text(encoding="utf-8"))
    docs = {p.name: p.read_text(encoding="utf-8") for p in config.DEFAULT_DATA_DIR.glob("*.md")}
    return items, docs


@pytest.mark.parametrize(
    ("tag", "rule"), [("gloss", is_glossed), ("shared_kanji", shares_han_word)]
)
def test_bundled_tags_follow_the_rule(tag, rule):
    items, docs = _bundled_items_and_docs()
    wrong = [
        i["question"] for i in items if bool(i.get(tag)) != rule(i["question"], docs[i["source"]])
    ]
    assert wrong == []


def test_clean_cross_lingual_questions_share_no_bm25_token_with_their_document(
    bundled_hashing_eval,
):
    # "Clean" must mean that a lexical retriever has nothing to match.
    items, docs = _bundled_items_and_docs()
    split = {r["question"]: r["split"] for r in bundled_hashing_eval["rows"]}
    shared = {
        i["question"]: sorted(
            set(tokenize(i["question"], query=True)) & set(tokenize(docs[i["source"]]))
        )
        for i in items
        if split[i["question"]] == "cross-lingual clean"
    }
    assert len(shared) >= 8
    assert {q: t for q, t in shared.items() if t} == {}


def test_bundled_eval_separates_retrieval_from_random(bundled_hashing_eval):
    summary = bundled_hashing_eval["summary"]["all"]
    assert summary["random_recall"] < 0.15
    assert summary["recall"] > 3 * summary["random_recall"]
    assert summary["rr"] > 3 * summary["random_rr"]


def test_marker_records_model_revision_and_chunk_settings(tiny_corpus, tmp_path):
    ingest.build_index(tiny_corpus, tmp_path / "index", HASHING)
    recorded = read_marker(tmp_path / "index")["settings"]
    assert recorded == HASHING.to_dict()
    assert recorded["revision"] == config.DEFAULT_MODEL_REVISION
    assert {"chunk_tokens", "overlap_sentences", "model"} <= recorded.keys()


def test_default_model_revision_is_pinned_but_other_models_are_not(monkeypatch):
    monkeypatch.delenv("RAG_KB_MODEL", raising=False)
    monkeypatch.delenv("RAG_KB_MODEL_REVISION", raising=False)
    assert config.IndexSettings.from_env().revision == config.DEFAULT_MODEL_REVISION
    monkeypatch.setenv("RAG_KB_MODEL", "someone/other-model")
    assert config.IndexSettings.from_env().revision == "main"


def test_non_utf8_file_is_skipped_with_a_warning_naming_it(tmp_path, caplog):
    corpus = tmp_path / "corpus"
    corpus.mkdir()
    (corpus / "good.md").write_text("Trains run on rails.", encoding="utf-8")
    (corpus / "sjis.md").write_bytes("日本の四季と行事".encode("shift_jis"))
    with caplog.at_level("WARNING", logger="rag_kb.ingest"):
        docs = ingest.load_documents(corpus)
    assert [d.metadata["source"] for d in docs] == ["good.md"]
    assert "sjis.md" in caplog.text and "not valid UTF-8" in caplog.text


def test_broken_pdf_is_skipped_with_a_warning(tmp_path, caplog):
    (tmp_path / "broken.pdf").write_bytes(b"%PDF-1.4 not really a pdf")
    (tmp_path / "ok.txt").write_text("fine", encoding="utf-8")
    with caplog.at_level("WARNING", logger="rag_kb.ingest"):
        docs = ingest.load_documents(tmp_path)
    assert [d.metadata["source"] for d in docs] == ["ok.txt"]
    assert "broken.pdf" in caplog.text
